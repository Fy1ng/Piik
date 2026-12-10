package forwarding

import (
	"context"
	"encoding/binary"
	"errors"
	"io"
	"net"
	"os"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/livekit/livekit-server/pkg/sfu"
	"github.com/livekit/livekit-server/pkg/sfu/buffer"
	"github.com/livekit/livekit-server/pkg/sfu/pacer"
	"github.com/livekit/mediatransportutil/pkg/codec"
	"github.com/livekit/protocol/livekit"
	"github.com/livekit/protocol/logger"
	"github.com/pion/rtcp"
	"github.com/pion/rtp"
	"github.com/pion/stun/v4"
	"github.com/pion/webrtc/v4"
)

func buildSTUNBindingRequest(t *testing.T, username string) []byte {
	t.Helper()
	msg, err := stun.Build(stun.TransactionID, stun.BindingRequest, stun.NewUsername(username))
	if err != nil {
		t.Fatal(err)
	}
	return msg.Raw
}

func writeTestRFC4571(t *testing.T, conn net.Conn, payload []byte) {
	t.Helper()
	frame := make([]byte, 2+len(payload))
	binary.BigEndian.PutUint16(frame[:2], uint16(len(payload)))
	copy(frame[2:], payload)
	if err := writeFull(conn, frame); err != nil {
		t.Fatal(err)
	}
}

func TestTCPMuxWildcardPublicIPSurvivesDuplicateCleanup(t *testing.T) {
	ln, err := net.Listen("tcp4", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	mux, err := NewTCPMux(TCPMuxParams{
		Listener:      ln,
		PublicAddress: "39.96.87.13",
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = mux.Close() })

	// Simulate Pion gathering over two local NICs (e.g. docker0 + eth0) both
	// rewritten to the same SFU_PUBLIC_IP, followed by duplicate-candidate cleanup.
	h1, err := mux.GetConnByUfrag("ufragMulti", false, net.IPv4(172, 17, 0, 1))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = h1.Close() })

	h2, err := mux.GetConnByUfrag("ufragMulti", false, net.IPv4(172, 20, 0, 10))
	if err != nil {
		t.Fatal(err)
	}
	if err := h2.Close(); err != nil {
		t.Fatal(err)
	}

	client, err := net.Dial("tcp4", ln.Addr().String())
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = client.Close() })

	req := buildSTUNBindingRequest(t, "ufragMulti:remote")
	writeTestRFC4571(t, client, req)

	buf := make([]byte, 2048)
	if err := h1.SetReadDeadline(time.Now().Add(2 * time.Second)); err != nil {
		t.Fatal(err)
	}
	n, raddr, err := h1.ReadFrom(buf)
	if err != nil {
		t.Fatalf("handle 1 failed after duplicate handle 2 closed: %v", err)
	}
	if n != len(req) || raddr == nil {
		t.Fatalf("unexpected read result: n=%d raddr=%v", n, raddr)
	}
	if _, active := mux.QueuedBytes("ufragMulti"); !active {
		t.Fatal("expected active TCP connection for ufragMulti")
	}
}

func TestTCPMuxPriorityAndVideoOverflowDrop(t *testing.T) {
	ln, err := net.Listen("tcp4", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	mux, err := NewTCPMux(TCPMuxParams{
		Listener:            ln,
		WriteQueueBytes:     8 * 1024,
		HighPriorityPackets: 64,
		KernelWriteBuffer:   8 * 1024,
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = mux.Close() })

	h, err := mux.GetConnByUfrag("ufragPrio", false, net.IPv4(127, 0, 0, 1))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = h.Close() })

	client, err := net.Dial("tcp4", ln.Addr().String())
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = client.Close() })
	if tc, ok := client.(*net.TCPConn); ok {
		_ = tc.SetReadBuffer(8 * 1024)
	}

	req := buildSTUNBindingRequest(t, "ufragPrio:remote")
	writeTestRFC4571(t, client, req)

	buf := make([]byte, 2048)
	if err := h.SetReadDeadline(time.Now().Add(2 * time.Second)); err != nil {
		t.Fatal(err)
	}
	_, raddr, err := h.ReadFrom(buf)
	if err != nil {
		t.Fatal(err)
	}

	// Stop reading on client and flood video packets (RTP PT=102) until both the
	// kernel socket buffer and user-space video queue saturate.
	videoPkt := make([]byte, 1200)
	videoPkt[0] = 0x80
	videoPkt[1] = 102 // H.264 / video PT

	for range 600 {
		if n, err := h.WriteTo(videoPkt, raddr); err != nil || n != len(videoPkt) {
			t.Fatalf("video write blocked or errored: n=%d err=%v", n, err)
		}
	}

	// Enqueue high-priority STUN, SRTCP (PT=200 -> 72), and Opus audio (PT=111) while congested.
	stunPkt := buildSTUNBindingRequest(t, "ufragPrio:consent")
	rtcpPkt := []byte{0x80, 200, 0x00, 0x01, 0xde, 0xad, 0xbe, 0xef}
	audioPkt := make([]byte, 120)
	audioPkt[0] = 0x80
	audioPkt[1] = 111
	copy(audioPkt[12:], []byte("opus-priority"))

	for _, pkt := range [][]byte{stunPkt, rtcpPkt, audioPkt} {
		if n, err := h.WriteTo(pkt, raddr); err != nil || n != len(pkt) {
			t.Fatalf("high-priority write failed: n=%d err=%v", n, err)
		}
	}

	// Drain on client and confirm framing is 100% intact and all three high-priority
	// packets arrive with zero drops.
	_ = client.SetReadDeadline(time.Now().Add(3 * time.Second))
	readBuf := make([]byte, 4096)
	var gotStun, gotRTCP, gotAudio bool
	videoReceived := 0
	for {
		n, err := readRFC4571Packet(client, readBuf)
		if err != nil {
			if os.IsTimeout(err) {
				break
			}
			t.Fatalf("RFC 4571 framing corrupted or unexpected read error: %v", err)
		}
		pkt := readBuf[:n]
		switch {
		case pkt[0] < 4:
			gotStun = true
		case pkt[0] >= 128 && pkt[0] <= 191 && (pkt[1]&0x7f) == 72:
			gotRTCP = true
		case pkt[0] >= 128 && pkt[0] <= 191 && (pkt[1]&0x7f) == 111:
			gotAudio = true
		default:
			videoReceived++
		}
		if gotStun && gotRTCP && gotAudio {
			// Give a brief chance to confirm no framing error on next packet, then stop.
			_ = client.SetReadDeadline(time.Now().Add(50 * time.Millisecond))
		}
	}
	if !gotStun || !gotRTCP || !gotAudio {
		t.Fatalf("missing high-priority packets: stun=%t rtcp=%t audio=%t", gotStun, gotRTCP, gotAudio)
	}
	if videoReceived >= 600 {
		t.Fatalf("expected overflowing video packets to be dropped, received all %d", videoReceived)
	}
}

func TestTCPMuxReadDeadlineAndCloseUnblock(t *testing.T) {
	ln, err := net.Listen("tcp4", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	mux, err := NewTCPMux(TCPMuxParams{Listener: ln})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = mux.Close() })

	h, err := mux.GetConnByUfrag("ufragDeadline", false, net.IPv4(127, 0, 0, 1))
	if err != nil {
		t.Fatal(err)
	}

	errCh := make(chan error, 1)
	go func() {
		buf := make([]byte, 64)
		_, _, err := h.ReadFrom(buf)
		errCh <- err
	}()

	time.Sleep(15 * time.Millisecond)
	if err := h.SetReadDeadline(time.Now()); err != nil {
		t.Fatal(err)
	}
	select {
	case err := <-errCh:
		if !errors.Is(err, os.ErrDeadlineExceeded) {
			t.Fatalf("expected os.ErrDeadlineExceeded, got %v", err)
		}
	case <-time.After(time.Second):
		t.Fatal("SetReadDeadline did not unblock active ReadFrom")
	}

	if err := h.SetReadDeadline(time.Time{}); err != nil {
		t.Fatal(err)
	}
	go func() {
		buf := make([]byte, 64)
		_, _, err := h.ReadFrom(buf)
		errCh <- err
	}()
	time.Sleep(15 * time.Millisecond)
	if err := h.Close(); err != nil {
		t.Fatal(err)
	}
	select {
	case err := <-errCh:
		if !errors.Is(err, io.ErrClosedPipe) {
			t.Fatalf("expected io.ErrClosedPipe on Close, got %v", err)
		}
	case <-time.After(time.Second):
		t.Fatal("Close did not unblock active ReadFrom")
	}
}

func TestTCPMuxSocketWriteErrorPropagates(t *testing.T) {
	ln, err := net.Listen("tcp4", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	mux, err := NewTCPMux(TCPMuxParams{Listener: ln})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = mux.Close() })

	h, err := mux.GetConnByUfrag("ufragErr", false, net.IPv4(127, 0, 0, 1))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = h.Close() })

	client, err := net.Dial("tcp4", ln.Addr().String())
	if err != nil {
		t.Fatal(err)
	}
	req := buildSTUNBindingRequest(t, "ufragErr:remote")
	writeTestRFC4571(t, client, req)

	buf := make([]byte, 2048)
	_ = h.SetReadDeadline(time.Now().Add(2 * time.Second))
	_, raddr, err := h.ReadFrom(buf)
	if err != nil {
		t.Fatal(err)
	}
	_ = client.Close()

	// Repeated writes after peer close must surface an error rather than faking success.
	deadline := time.Now().Add(2 * time.Second)
	var writeErr error
	payload := make([]byte, 1200)
	payload[0] = 0x80
	payload[1] = 102
	for time.Now().Before(deadline) {
		if _, err := h.WriteTo(payload, raddr); err != nil {
			writeErr = err
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
	if writeErr == nil {
		t.Fatal("expected WriteTo to surface error after remote TCP socket closed")
	}
}

type captureWriteStream struct {
	mu      sync.Mutex
	headers []rtp.Header
}

func (s *captureWriteStream) WriteRTP(header *rtp.Header, _ []byte) (int, error) {
	s.mu.Lock()
	s.headers = append(s.headers, *header)
	s.mu.Unlock()
	return header.MarshalSize(), nil
}

func (s *captureWriteStream) Write(b []byte) (int, error) { return len(b), nil }

func (s *captureWriteStream) snapshot() []rtp.Header {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make([]rtp.Header, len(s.headers))
	copy(out, s.headers)
	return out
}

type captureTrackContext struct {
	webrtc.TrackLocalContext
	stream webrtc.TrackLocalWriter
	ssrc   webrtc.SSRC
	codec  webrtc.RTPCodecParameters
}

func (c *captureTrackContext) CodecParameters() []webrtc.RTPCodecParameters { return []webrtc.RTPCodecParameters{c.codec} }
func (c *captureTrackContext) HeaderExtensions() []webrtc.RTPHeaderExtensionParameter { return nil }
func (c *captureTrackContext) SSRC() webrtc.SSRC                         { return c.ssrc }
func (c *captureTrackContext) SSRCRetransmission() webrtc.SSRC           { return 0 }
func (c *captureTrackContext) SSRCForwardErrorCorrection() webrtc.SSRC   { return 0 }
func (c *captureTrackContext) WriteStream() webrtc.TrackLocalWriter      { return c.stream }
func (c *captureTrackContext) ID() string                                { return "capture-ctx" }

func TestOutputCongestionDropFrameBoundaryAndZeroSeqGap(t *testing.T) {
	vp8Codec := webrtc.RTPCodecParameters{
		RTPCodecCapability: webrtc.RTPCodecCapability{MimeType: webrtc.MimeTypeVP8, ClockRate: 90_000},
		PayloadType:        96,
	}
	log := logger.GetLogger()
	pliCount := atomic.Int32{}
	source, err := NewSource(SourceOptions{
		ID: "congestion-src", StreamID: "congestion-src", Codec: vp8Codec,
		Formats: []LayerFormat{{Width: 1280, Height: 720, Bitrate: 4_000_000}},
		OnRTCP: func(_ int, pkts []rtcp.Packet) {
			for _, pkt := range pkts {
				if _, ok := pkt.(*rtcp.PictureLossIndication); ok {
					pliCount.Add(1)
				}
			}
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(source.Close)
	if err := source.BindLayer(0, 12345, webrtc.RTPParameters{Codecs: []webrtc.RTPCodecParameters{vp8Codec}}); err != nil {
		t.Fatal(err)
	}

	factory := buffer.NewFactoryOfBufferFactory(buffer.InitPacketBufferSizeVideo, buffer.InitPacketBufferSizeAudio).CreateBufferFactory()
	dt, err := sfu.NewDownTrack(sfu.DownTrackParams{
		Codecs: []webrtc.RTPCodecParameters{vp8Codec}, Source: livekit.TrackSource_SCREEN_SHARE,
		Receiver: source, BufferFactory: factory, SubID: "viewer-congestion",
		StreamID: source.StreamID(), MaxTrack: buffer.InitPacketBufferSizeVideo,
		Pacer: pacer.NewPassThrough(log, nil), Logger: log, Listener: &outputListener{},
		RTCPWriter: func([]rtcp.Packet) error { return nil },
		DisableSenderReportPassThrough: true,
		EnableStartAtDesiredQuality:    true,
	})
	if err != nil {
		t.Fatal(err)
	}

	sink := &captureWriteStream{}
	if _, err := dt.Bind(&captureTrackContext{stream: sink, ssrc: 99999, codec: vp8Codec}); err != nil {
		t.Fatal(err)
	}
	dt.SetConnected()

	output := NewOutput(dt, 4_000_000)
	t.Cleanup(output.Close)

	var queued atomic.Int64
	output.congestionProbe = func() (int64, bool) {
		return queued.Load(), true
	}
	output.SetMaxSpatialLayer(0)
	output.Reconcile()

	makeVP8Ext := func(seq uint16, ts uint32, key, start, marker bool) *buffer.ExtPacket {
		// Minimal valid VP8 RTP payload descriptor + 1st byte of VP8 payload header
		// (bit 0 == 0 means keyframe, bit 0 == 1 means interframe).
		desc := byte(0x00)
		if start {
			desc = 0x10
		}
		frameByte := byte(0x01) // interframe
		if key && start {
			frameByte = 0x00 // keyframe
		}
		payload := []byte{desc, frameByte, 0x00, 0x00, 0x9d, 0x01, 0x2a, 0x00, 0x05, 0xd0, 0x02}
		vp8 := &codec.VP8{S: start, IsKeyFrame: key && start}
		return &buffer.ExtPacket{
			Packet: &rtp.Packet{
				Header: rtp.Header{
					Version: 2, PayloadType: 96, SequenceNumber: seq, Timestamp: ts, SSRC: 12345, Marker: marker,
				},
				Payload: payload,
			},
			ExtSequenceNumber: uint64(seq),
			ExtTimestamp:      uint64(ts),
			IsKeyFrame:        key && start,
			VP8:               vp8,
			Arrival:           time.Now().UnixNano(),
		}
	}

	// Frame 1 (keyframe, 2 packets): forwarded cleanly.
	output.WriteRTP(makeVP8Ext(1, 3000, true, true, false), 0)
	output.WriteRTP(makeVP8Ext(2, 3000, false, false, true), 0)

	// Frame 2 (delta, 2 packets): congestion spikes MID-FRAME after packet 1.
	// Packet 2 MUST still be forwarded so Frame 2 is never truncated mid-frame.
	output.WriteRTP(makeVP8Ext(3, 6000, false, true, false), 0)
	queued.Store(tcpCongestionHighWater + 1024)
	output.WriteRTP(makeVP8Ext(4, 6000, false, false, true), 0)
	if got := len(sink.snapshot()); got != 4 {
		t.Fatalf("mid-frame congestion truncated Frame 2: forwarded %d packets, want 4", got)
	}

	// Frame 3 (delta, 2 packets): starts while congested -> entire frame dropped.
	output.WriteRTP(makeVP8Ext(5, 9000, false, true, false), 0)
	output.WriteRTP(makeVP8Ext(6, 9000, false, false, true), 0)

	// Frame 4 (delta, 2 packets): starts congested, clears MID-FRAME after packet 1.
	// Packet 2 MUST remain dropped so partial Frame 4 is never sent.
	output.WriteRTP(makeVP8Ext(7, 12000, false, true, false), 0)
	queued.Store(tcpCongestionLowWater - 1024)
	output.WriteRTP(makeVP8Ext(8, 12000, false, false, true), 0)

	if output.CongestionDroppedPackets() != 4 {
		t.Fatalf("CongestionDroppedPackets = %d, want 4", output.CongestionDroppedPackets())
	}
	if output.State().Paused {
		t.Fatal("congestion dropping must not mark Output paused or drop host encoder demand")
	}

	// Frame 5 (delta, 1 packet): starts after queue cleared -> triggers DownTrack.Resync()
	// + PLI and drops delta frame until a fresh keyframe arrives.
	output.WriteRTP(makeVP8Ext(9, 15000, false, true, true), 0)
	if got := len(sink.snapshot()); got != 4 {
		t.Fatalf("delta Frame 5 forwarded before resync keyframe: got %d packets, want 4", got)
	}
	// Verify Resync triggered PLI callback BEFORE feeding the recovery keyframe
	// (otherwise arriving keyframe cancels the pending PLI request immediately).
	deadline := time.Now().Add(2 * time.Second)
	for pliCount.Load() == 0 && time.Now().Before(deadline) {
		time.Sleep(5 * time.Millisecond)
	}
	if pliCount.Load() == 0 {
		t.Fatal("expected DownTrack.Resync on congestion recovery to emit PLI")
	}

	// Frame 6 (fresh keyframe, 2 packets): resumes forwarding with ZERO wire RTP sequence gap!
	output.WriteRTP(makeVP8Ext(10, 18000, true, true, false), 0)
	output.WriteRTP(makeVP8Ext(11, 18000, false, false, true), 0)

	headers := sink.snapshot()
	if len(headers) != 6 {
		t.Fatalf("expected 6 total forwarded packets (Frames 1, 2, 6), got %d", len(headers))
	}
	for i := 1; i < len(headers); i++ {
		wantSeq := headers[i-1].SequenceNumber + 1
		if headers[i].SequenceNumber != wantSeq {
			t.Fatalf("RTP sequence gap at index %d: prev=%d got=%d want=%d",
				i, headers[i-1].SequenceNumber, headers[i].SequenceNumber, wantSeq)
		}
	}
	_ = context.Background()
}

func TestTCPMuxCloseAbortsPendingPreStunConnImmediately(t *testing.T) {
	ln, err := net.Listen("tcp4", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	mux, err := NewTCPMux(TCPMuxParams{
		Listener:             ln,
		FirstStunBindTimeout: 30 * time.Second,
	})
	if err != nil {
		t.Fatal(err)
	}
	silent, err := net.Dial("tcp4", ln.Addr().String())
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = silent.Close() })
	// Give acceptLoop a moment to park the silent socket in handleConn.
	time.Sleep(30 * time.Millisecond)

	start := time.Now()
	if err := mux.Close(); err != nil {
		t.Fatal(err)
	}
	if elapsed := time.Since(start); elapsed > time.Second {
		t.Fatalf("TCPMux.Close blocked %v waiting on pre-STUN socket", elapsed)
	}
}

func TestTCPMuxSiblingResetDoesNotBreakHealthyConn(t *testing.T) {
	ln, err := net.Listen("tcp4", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	mux, err := NewTCPMux(TCPMuxParams{Listener: ln, PublicAddress: "39.96.87.13"})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = mux.Close() })

	h, err := mux.GetConnByUfrag("ufragSib", false, net.IPv4(127, 0, 0, 1))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = h.Close() })

	c1, err := net.Dial("tcp4", ln.Addr().String())
	if err != nil {
		t.Fatal(err)
	}
	c2, err := net.Dial("tcp4", ln.Addr().String())
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = c2.Close() })

	req1 := buildSTUNBindingRequest(t, "ufragSib:c1")
	req2 := buildSTUNBindingRequest(t, "ufragSib:c2")
	writeTestRFC4571(t, c1, req1)
	writeTestRFC4571(t, c2, req2)

	buf := make([]byte, 2048)
	_ = h.SetReadDeadline(time.Now().Add(2 * time.Second))
	if _, _, err := h.ReadFrom(buf); err != nil {
		t.Fatal(err)
	}
	if _, _, err := h.ReadFrom(buf); err != nil {
		t.Fatal(err)
	}

	// Abruptly reset c1 (RST via SetLinger(0)) and verify c2 stays completely healthy.
	if tc, ok := c1.(*net.TCPConn); ok {
		_ = tc.SetLinger(0)
	}
	_ = c1.Close()
	time.Sleep(30 * time.Millisecond)

	req3 := buildSTUNBindingRequest(t, "ufragSib:after-reset")
	writeTestRFC4571(t, c2, req3)
	_ = h.SetReadDeadline(time.Now().Add(2 * time.Second))
	n, _, err := h.ReadFrom(buf)
	if err != nil || n != len(req3) {
		t.Fatalf("healthy sibling read failed after peer reset: n=%d err=%v", n, err)
	}
}

func TestTCPMuxConcurrentReleaseAndReacquire(t *testing.T) {
	ln, err := net.Listen("tcp4", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	mux, err := NewTCPMux(TCPMuxParams{
		Listener:                     ln,
		PublicAddress:                "39.96.87.13",
		AliveDurationForConnFromStun: 5 * time.Millisecond,
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = mux.Close() })

	var wg sync.WaitGroup
	for range 8 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for range 50 {
				h, err := mux.GetConnByUfrag("ufragRace", false, net.IPv4(127, 0, 0, 1))
				if err != nil {
					t.Errorf("GetConnByUfrag failed: %v", err)
					return
				}
				// Verify handle is not already dead before closing.
				_ = h.SetReadDeadline(time.Now().Add(time.Millisecond))
				buf := make([]byte, 32)
				_, _, readErr := h.ReadFrom(buf)
				if errors.Is(readErr, io.ErrClosedPipe) {
					t.Errorf("reacquired handle was already closed")
				}
				_ = h.Close()
			}
		}()
	}
	wg.Wait()
}

func TestOutputCongestionDropPerLayerIsolation(t *testing.T) {
	vp8Codec := webrtc.RTPCodecParameters{
		RTPCodecCapability: webrtc.RTPCodecCapability{MimeType: webrtc.MimeTypeVP8, ClockRate: 90_000},
		PayloadType:        96,
	}
	log := logger.GetLogger()
	source, err := NewSource(SourceOptions{
		ID: "layer-iso", StreamID: "layer-iso", Codec: vp8Codec,
		Formats: []LayerFormat{
			{Width: 640, Height: 360, Bitrate: 1_000_000},
			{Width: 1280, Height: 720, Bitrate: 3_000_000},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(source.Close)
	for i := range 2 {
		if err := source.BindLayer(i, uint32(1000+i), webrtc.RTPParameters{Codecs: []webrtc.RTPCodecParameters{vp8Codec}}); err != nil {
			t.Fatal(err)
		}
	}
	factory := buffer.NewFactoryOfBufferFactory(buffer.InitPacketBufferSizeVideo, buffer.InitPacketBufferSizeAudio).CreateBufferFactory()
	dt, err := sfu.NewDownTrack(sfu.DownTrackParams{
		Codecs: []webrtc.RTPCodecParameters{vp8Codec}, Source: livekit.TrackSource_SCREEN_SHARE,
		Receiver: source, BufferFactory: factory, SubID: "viewer-layers",
		StreamID: source.StreamID(), MaxTrack: buffer.InitPacketBufferSizeVideo,
		Pacer: pacer.NewPassThrough(log, nil), Logger: log, Listener: &outputListener{},
		RTCPWriter: func([]rtcp.Packet) error { return nil },
		DisableSenderReportPassThrough: true,
		EnableStartAtDesiredQuality:    true,
	})
	if err != nil {
		t.Fatal(err)
	}
	output := NewOutput(dt, 4_000_000)
	t.Cleanup(output.Close)

	var queued atomic.Int64
	output.congestionProbe = func() (int64, bool) { return queued.Load(), true }

	pkt := func(ts uint32) *buffer.ExtPacket {
		return &buffer.ExtPacket{Packet: &rtp.Packet{Header: rtp.Header{Timestamp: ts}}}
	}

	// Admit Layer 0 frame T1, then interleave Layer 1 frame T1 after congestion spikes:
	// Layer 0's already-admitted T1 tail packet MUST NOT be dropped!
	output.writeMu.Lock()
	if output.shouldDropCongestedFrameLocked(pkt(3000), 0) {
		t.Fatal("Layer 0 T1 start dropped under zero queue")
	}
	queued.Store(tcpCongestionHighWater + 1024)
	if !output.shouldDropCongestedFrameLocked(pkt(3000), 1) {
		t.Fatal("Layer 1 T1 should drop when congestion is already high")
	}
	if output.shouldDropCongestedFrameLocked(pkt(3000), 0) {
		t.Fatal("interleaved Layer 1 truncated Layer 0's already-admitted frame T1")
	}
	// Late packet from already-admitted Layer 0 T1 stays admitted even after T2 drops.
	if !output.shouldDropCongestedFrameLocked(pkt(6000), 0) {
		t.Fatal("Layer 0 T2 should drop under congestion")
	}
	if output.shouldDropCongestedFrameLocked(pkt(3000), 0) {
		t.Fatal("late packet from already-admitted T1 was wrongly dropped after T2 dropped")
	}
	// Late packet from dropped T2 stays dropped even after queue recovers on T3.
	queued.Store(0)
	if output.shouldDropCongestedFrameLocked(pkt(9000), 0) {
		t.Fatal("Layer 0 T3 should resume after queue drained")
	}
	if !output.shouldDropCongestedFrameLocked(pkt(6000), 0) {
		t.Fatal("late packet from previously dropped T2 should stay dropped")
	}
	if output.shouldDropCongestedFrameLocked(pkt(3000), 0) {
		t.Fatal("late packet from already-admitted T1 was wrongly dropped after T3 resumed")
	}
	output.writeMu.Unlock()
}
