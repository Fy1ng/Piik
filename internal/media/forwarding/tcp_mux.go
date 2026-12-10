package forwarding

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"net"
	"os"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/pion/ice/v4"
	"github.com/pion/logging"
	"github.com/pion/stun/v4"
)

const (
	defaultTCPReadBufferPackets  = 256
	// 2 MiB emergency cap keeps per-connection memory strictly bounded on 2 GB
	// servers while ensuring even unusually large 4K keyframes admitted below
	// the 128 KiB pre-SRTP threshold complete without post-SRTP tail truncation.
	defaultTCPWriteQueueBytes    = 2 * 1024 * 1024
	defaultTCPHighPriorityLimit  = 512
	defaultTCPKernelWriteBuffer  = 128 * 1024
	defaultTCPFirstStunTimeout   = 30 * time.Second
	defaultTCPUnclaimedAliveTime = 30 * time.Second
	maxTCPStreamingPacketBytes   = 65535
	tcpReceiveMTU                = 8192
	defaultPriorityAudioPT       = 111
)

// TCPMuxParams configures the congestion-aware passive ICE-TCP multiplexer.
type TCPMuxParams struct {
	Listener       net.Listener
	Logger         logging.LeveledLogger
	PublicAddress  string
	ReadBufferSize int
	// WriteQueueBytes bounds per-connection queued low-priority (video) bytes.
	WriteQueueBytes int
	// HighPriorityPackets bounds per-connection queued control/audio packets.
	HighPriorityPackets int
	// KernelWriteBuffer sets SO_SNDBUF on accepted TCP sockets when > 0.
	KernelWriteBuffer            int
	FirstStunBindTimeout         time.Duration
	AliveDurationForConnFromStun time.Duration
}

// TCPMux multiplexes incoming passive ICE-TCP connections by ICE ufrag, with
// strict control/audio priority queuing, bounded video write queues, and
// wildcard public-IP multi-NIC safety.
type TCPMux struct {
	params     TCPMuxParams
	wildcardIP bool

	mu         sync.Mutex
	closed     bool
	connsIPv4  map[string]map[string]*muxTCPPacketConn
	connsIPv6  map[string]map[string]*muxTCPPacketConn
	audioPTs   map[string]int32
	pending    map[net.Conn]struct{}
	wg         sync.WaitGroup
}

var _ ice.TCPMux = (*TCPMux)(nil)

func NewTCPMux(params TCPMuxParams) (*TCPMux, error) {
	if params.Listener == nil {
		return nil, errors.New("TCP mux listener is absent")
	}
	if _, ok := params.Listener.Addr().(*net.TCPAddr); !ok {
		return nil, ice.ErrGetTransportAddress
	}
	if params.Logger == nil {
		params.Logger = logging.NewDefaultLoggerFactory().NewLogger("sfu-tcp")
	}
	if params.ReadBufferSize <= 0 {
		params.ReadBufferSize = defaultTCPReadBufferPackets
	}
	if params.WriteQueueBytes <= 0 {
		params.WriteQueueBytes = defaultTCPWriteQueueBytes
	}
	if params.HighPriorityPackets <= 0 {
		params.HighPriorityPackets = defaultTCPHighPriorityLimit
	}
	if params.KernelWriteBuffer == 0 {
		params.KernelWriteBuffer = defaultTCPKernelWriteBuffer
	}
	if params.FirstStunBindTimeout <= 0 {
		params.FirstStunBindTimeout = defaultTCPFirstStunTimeout
	}
	if params.AliveDurationForConnFromStun <= 0 {
		params.AliveDurationForConnFromStun = defaultTCPUnclaimedAliveTime
	}

	mux := &TCPMux{
		params:     params,
		wildcardIP: params.PublicAddress != "",
		connsIPv4:  make(map[string]map[string]*muxTCPPacketConn),
		connsIPv6:  make(map[string]map[string]*muxTCPPacketConn),
		audioPTs:   make(map[string]int32),
		pending:    make(map[net.Conn]struct{}),
	}
	mux.wg.Add(1)
	go func() {
		defer mux.wg.Done()
		mux.acceptLoop()
	}()
	return mux, nil
}

// LocalAddr reports the bound TCP listener address for Pion's candidate gathering.
func (m *TCPMux) LocalAddr() net.Addr {
	return m.params.Listener.Addr()
}

// SetAudioPriority configures the RTP payload type prioritized as audio for a ufrag.
// Passing enabled=false disables SRTP payload-type prioritization (STUN/DTLS/SRTCP remain high priority).
func (m *TCPMux) SetAudioPriority(ufrag string, payloadType uint8, enabled bool) {
	if ufrag == "" {
		return
	}
	pt := int32(-1)
	if enabled {
		pt = int32(payloadType)
	}
	m.mu.Lock()
	if m.closed {
		m.mu.Unlock()
		return
	}
	m.audioPTs[ufrag] = pt
	var targets []*muxTCPPacketConn
	for _, c := range m.connsIPv4[ufrag] {
		targets = append(targets, c)
	}
	for _, c := range m.connsIPv6[ufrag] {
		targets = append(targets, c)
	}
	m.mu.Unlock()
	for _, c := range targets {
		c.setAudioPT(pt)
	}
}

// QueuedBytes reports the maximum pending write queue bytes across active TCP
// connections for ufrag, and whether at least one live TCP connection is attached.
func (m *TCPMux) QueuedBytes(ufrag string) (int64, bool) {
	if ufrag == "" {
		return 0, false
	}
	m.mu.Lock()
	if m.closed {
		m.mu.Unlock()
		return 0, false
	}
	var targets []*muxTCPPacketConn
	for _, c := range m.connsIPv4[ufrag] {
		targets = append(targets, c)
	}
	for _, c := range m.connsIPv6[ufrag] {
		targets = append(targets, c)
	}
	m.mu.Unlock()

	var maxQueued int64
	active := false
	for _, c := range targets {
		q, ok := c.queuedBytes()
		if ok {
			active = true
			if q > maxQueued {
				maxQueued = q
			}
		}
	}
	return maxQueued, active
}

func (m *TCPMux) localKey(local net.IP) string {
	if m.wildcardIP {
		return "*"
	}
	if local == nil {
		return ""
	}
	return local.String()
}

func (m *TCPMux) GetConnByUfrag(ufrag string, isIPv6 bool, local net.IP) (net.PacketConn, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.closed {
		return nil, io.ErrClosedPipe
	}
	key := m.localKey(local)
	conn, ok := m.getConnLocked(ufrag, isIPv6, key)
	if ok && !conn.closing {
		conn.clearAliveTimer()
	} else {
		var err error
		conn, err = m.createConnLocked(ufrag, isIPv6, local, key, false)
		if err != nil {
			return nil, err
		}
	}
	conn.refs++
	return newSharedTCPPacketConn(m, ufrag, isIPv6, key, conn), nil
}

func (m *TCPMux) releaseHandle(ufrag string, isIPv6 bool, key string, target *muxTCPPacketConn) error {
	m.mu.Lock()
	target.refs--
	shouldClose := target.refs <= 0 && !target.closing
	if shouldClose {
		target.closing = true
		m.unlinkConnLocked(ufrag, isIPv6, key, target)
	}
	m.mu.Unlock()
	if shouldClose {
		return target.Close()
	}
	return nil
}

func (m *TCPMux) RemoveConnByUfrag(ufrag string) {
	var removed []*muxTCPPacketConn
	m.mu.Lock()
	delete(m.audioPTs, ufrag)
	if conns, ok := m.connsIPv4[ufrag]; ok {
		delete(m.connsIPv4, ufrag)
		for _, c := range conns {
			c.closing = true
			removed = append(removed, c)
		}
	}
	if conns, ok := m.connsIPv6[ufrag]; ok {
		delete(m.connsIPv6, ufrag)
		for _, c := range conns {
			c.closing = true
			removed = append(removed, c)
		}
	}
	m.mu.Unlock()
	for _, c := range removed {
		_ = c.Close()
	}
}

func (m *TCPMux) Close() error {
	m.mu.Lock()
	if m.closed {
		m.mu.Unlock()
		return nil
	}
	m.closed = true
	var all []*muxTCPPacketConn
	for _, conns := range m.connsIPv4 {
		for _, c := range conns {
			c.closing = true
			all = append(all, c)
		}
	}
	for _, conns := range m.connsIPv6 {
		for _, c := range conns {
			c.closing = true
			all = append(all, c)
		}
	}
	pending := make([]net.Conn, 0, len(m.pending))
	for c := range m.pending {
		pending = append(pending, c)
	}
	clear(m.connsIPv4)
	clear(m.connsIPv6)
	clear(m.audioPTs)
	clear(m.pending)
	err := m.params.Listener.Close()
	m.mu.Unlock()

	for _, c := range pending {
		_ = c.Close()
	}
	for _, c := range all {
		_ = c.Close()
	}
	m.wg.Wait()
	return err
}

func (m *TCPMux) getConnLocked(ufrag string, isIPv6 bool, key string) (*muxTCPPacketConn, bool) {
	var byUfrag map[string]map[string]*muxTCPPacketConn
	if isIPv6 {
		byUfrag = m.connsIPv6
	} else {
		byUfrag = m.connsIPv4
	}
	conns := byUfrag[ufrag]
	if conns == nil {
		return nil, false
	}
	c, ok := conns[key]
	return c, ok
}

func (m *TCPMux) createConnLocked(ufrag string, isIPv6 bool, local net.IP, key string, fromStun bool) (*muxTCPPacketConn, error) {
	addr, ok := m.LocalAddr().(*net.TCPAddr)
	if !ok {
		return nil, ice.ErrGetTransportAddress
	}
	localAddr := *addr
	if !m.wildcardIP && local != nil {
		localAddr.IP = append(net.IP(nil), local...)
	}
	audioPT := int32(defaultPriorityAudioPT)
	if configured, exists := m.audioPTs[ufrag]; exists {
		audioPT = configured
	}
	var alive time.Duration
	if fromStun {
		alive = m.params.AliveDurationForConnFromStun
	}
	var onExpire func(*muxTCPPacketConn)
	if fromStun && m.params.AliveDurationForConnFromStun > 0 {
		onExpire = func(target *muxTCPPacketConn) {
			m.expireUnclaimed(ufrag, isIPv6, key, target)
		}
	}
	conn := newMuxTCPPacketConn(muxTCPPacketParams{
		localAddr:           &localAddr,
		logger:              m.params.Logger,
		readBuffer:          m.params.ReadBufferSize,
		writeQueueBytes:     m.params.WriteQueueBytes,
		highPriorityPackets: m.params.HighPriorityPackets,
		aliveDuration:       alive,
		onExpire:            onExpire,
		audioPT:             audioPT,
	})
	var byUfrag map[string]map[string]*muxTCPPacketConn
	if isIPv6 {
		byUfrag = m.connsIPv6
	} else {
		byUfrag = m.connsIPv4
	}
	conns := byUfrag[ufrag]
	if conns == nil {
		conns = make(map[string]*muxTCPPacketConn)
		byUfrag[ufrag] = conns
	}
	conns[key] = conn

	m.wg.Add(1)
	go func() {
		defer m.wg.Done()
		<-conn.closedChan
		m.removeConnByKey(ufrag, isIPv6, key, conn)
	}()
	return conn, nil
}

func (m *TCPMux) expireUnclaimed(ufrag string, isIPv6 bool, key string, target *muxTCPPacketConn) {
	m.mu.Lock()
	shouldClose := target != nil && target.refs == 0 && !target.closing
	if shouldClose {
		target.closing = true
		m.unlinkConnLocked(ufrag, isIPv6, key, target)
	}
	m.mu.Unlock()
	if shouldClose {
		_ = target.Close()
	}
}

func (m *TCPMux) removeConnByKey(ufrag string, isIPv6 bool, key string, target *muxTCPPacketConn) {
	m.mu.Lock()
	m.unlinkConnLocked(ufrag, isIPv6, key, target)
	m.mu.Unlock()
}

func (m *TCPMux) unlinkConnLocked(ufrag string, isIPv6 bool, key string, target *muxTCPPacketConn) {
	var byUfrag map[string]map[string]*muxTCPPacketConn
	if isIPv6 {
		byUfrag = m.connsIPv6
	} else {
		byUfrag = m.connsIPv4
	}
	if conns, ok := byUfrag[ufrag]; ok {
		if existing, exists := conns[key]; exists && existing == target {
			delete(conns, key)
			if len(conns) == 0 {
				delete(byUfrag, ufrag)
			}
		}
	}
	if len(m.connsIPv4[ufrag]) == 0 && len(m.connsIPv6[ufrag]) == 0 {
		delete(m.audioPTs, ufrag)
	}
}

func (m *TCPMux) acceptLoop() {
	for {
		conn, err := m.params.Listener.Accept()
		if err != nil {
			return
		}
		if tcpConn, ok := conn.(*net.TCPConn); ok {
			_ = tcpConn.SetNoDelay(true)
			if m.params.KernelWriteBuffer > 0 {
				_ = tcpConn.SetWriteBuffer(m.params.KernelWriteBuffer)
			}
		}
		m.mu.Lock()
		if m.closed {
			m.mu.Unlock()
			_ = conn.Close()
			return
		}
		m.pending[conn] = struct{}{}
		m.wg.Add(1)
		m.mu.Unlock()
		go func() {
			defer m.wg.Done()
			m.handleConn(conn)
		}()
	}
}

func (m *TCPMux) untrackPending(conn net.Conn) {
	m.mu.Lock()
	delete(m.pending, conn)
	m.mu.Unlock()
}

func (m *TCPMux) handleConn(conn net.Conn) {
	handedOff := false
	defer func() {
		if !handedOff {
			m.untrackPending(conn)
			_ = conn.Close()
		}
	}()

	buf := make([]byte, 512)
	if m.params.FirstStunBindTimeout > 0 {
		_ = conn.SetReadDeadline(time.Now().Add(m.params.FirstStunBindTimeout))
	}
	n, err := readRFC4571Packet(conn, buf)
	if err != nil {
		return
	}
	_ = conn.SetReadDeadline(time.Time{})

	raw := make([]byte, n)
	copy(raw, buf[:n])
	msg := &stun.Message{Raw: raw}
	if err := msg.Decode(); err != nil || msg.Type.Method != stun.MethodBinding {
		return
	}
	attr, err := msg.Get(stun.AttrUsername)
	if err != nil {
		return
	}
	ufrag := strings.Split(string(attr), ":")[0]
	if ufrag == "" {
		return
	}
	host, _, err := net.SplitHostPort(conn.RemoteAddr().String())
	if err != nil {
		return
	}
	remoteIP := net.ParseIP(host)
	if remoteIP == nil {
		return
	}
	isIPv6 := remoteIP.To4() == nil
	localAddr, ok := conn.LocalAddr().(*net.TCPAddr)
	if !ok {
		return
	}
	key := m.localKey(localAddr.IP)

	m.mu.Lock()
	delete(m.pending, conn)
	if m.closed {
		m.mu.Unlock()
		return
	}
	packetConn, exists := m.getConnLocked(ufrag, isIPv6, key)
	if !exists || packetConn.closing {
		packetConn, err = m.createConnLocked(ufrag, isIPv6, localAddr.IP, key, true)
		if err != nil {
			m.mu.Unlock()
			return
		}
	}
	m.mu.Unlock()

	if err := packetConn.addConn(conn, raw); err != nil {
		return
	}
	handedOff = true
}

type tcpStreamingPacket struct {
	data  []byte
	rAddr net.Addr
	err   error
}

type muxTCPPacketParams struct {
	localAddr           net.Addr
	logger              logging.LeveledLogger
	readBuffer          int
	writeQueueBytes     int
	highPriorityPackets int
	aliveDuration       time.Duration
	onExpire            func(*muxTCPPacketConn)
	audioPT             int32
}

type muxTCPPacketConn struct {
	params     muxTCPPacketParams
	audioPT    atomic.Int32
	// refs and closing are guarded exclusively by TCPMux.mu.
	refs       int32
	closing    bool
	recvChan   chan tcpStreamingPacket
	closedChan chan struct{}
	closeOnce  sync.Once
	wg         sync.WaitGroup

	mu         sync.Mutex
	conns      map[string]*priorityTCPConn
	aliveTimer *time.Timer
}

func newMuxTCPPacketConn(params muxTCPPacketParams) *muxTCPPacketConn {
	c := &muxTCPPacketConn{
		params:     params,
		recvChan:   make(chan tcpStreamingPacket, params.readBuffer),
		closedChan: make(chan struct{}),
		conns:      make(map[string]*priorityTCPConn),
	}
	c.audioPT.Store(params.audioPT)
	if params.aliveDuration > 0 {
		expire := params.onExpire
		if expire == nil {
			expire = func(target *muxTCPPacketConn) { _ = target.Close() }
		}
		c.mu.Lock()
		c.aliveTimer = time.AfterFunc(params.aliveDuration, func() {
			expire(c)
		})
		c.mu.Unlock()
	}
	return c
}

func (t *muxTCPPacketConn) clearAliveTimer() {
	t.mu.Lock()
	if t.aliveTimer != nil {
		t.aliveTimer.Stop()
		t.aliveTimer = nil
	}
	t.mu.Unlock()
}

func (t *muxTCPPacketConn) setAudioPT(pt int32) {
	t.audioPT.Store(pt)
	t.mu.Lock()
	for _, conn := range t.conns {
		conn.audioPT.Store(pt)
	}
	t.mu.Unlock()
}

func (t *muxTCPPacketConn) queuedBytes() (int64, bool) {
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.isClosed() || len(t.conns) == 0 {
		return 0, false
	}
	var maxQ int64
	active := false
	for _, conn := range t.conns {
		if !conn.isClosed() {
			active = true
			if q := conn.queuedBytes.Load(); q > maxQ {
				maxQ = q
			}
		}
	}
	return maxQ, active
}

func (t *muxTCPPacketConn) isClosed() bool {
	select {
	case <-t.closedChan:
		return true
	default:
		return false
	}
}

func (t *muxTCPPacketConn) addConn(rawConn net.Conn, firstPacket []byte) error {
	t.mu.Lock()
	if t.isClosed() {
		t.mu.Unlock()
		return io.ErrClosedPipe
	}
	rKey := rawConn.RemoteAddr().String()
	if _, exists := t.conns[rKey]; exists {
		t.mu.Unlock()
		return fmt.Errorf("duplicate TCP remote address: %s", rKey)
	}
	pConn := newPriorityTCPConn(rawConn, t.params.writeQueueBytes, t.params.highPriorityPackets, t.audioPT.Load())
	t.conns[rKey] = pConn
	t.wg.Add(1)
	t.mu.Unlock()

	go func() {
		defer t.wg.Done()
		if firstPacket != nil {
			select {
			case <-t.closedChan:
				return
			case t.recvChan <- tcpStreamingPacket{data: firstPacket, rAddr: rawConn.RemoteAddr()}:
			}
		}
		t.readLoop(rKey, pConn)
	}()
	return nil
}

func (t *muxTCPPacketConn) readLoop(rKey string, pConn *priorityTCPConn) {
	buf := make([]byte, tcpReceiveMTU)
	for {
		n, err := readRFC4571Packet(pConn.conn, buf)
		if err != nil {
			// Remove only this individual TCP socket. Do not inject a terminal
			// error into recvChan: a single probe/sibling reset must never abort
			// the shared passive candidate's recvLoop in Pion ICE.
			t.removeConn(rKey, pConn)
			return
		}
		pkt := make([]byte, n)
		copy(pkt, buf[:n])
		t.deliver(tcpStreamingPacket{data: pkt, rAddr: pConn.conn.RemoteAddr()})
	}
}

func (t *muxTCPPacketConn) deliver(pkt tcpStreamingPacket) {
	select {
	case t.recvChan <- pkt:
	case <-t.closedChan:
	}
}

func (t *muxTCPPacketConn) removeConn(rKey string, pConn *priorityTCPConn) bool {
	t.mu.Lock()
	if existing, ok := t.conns[rKey]; ok && existing == pConn {
		delete(t.conns, rKey)
	}
	empty := len(t.conns) == 0
	t.mu.Unlock()
	_ = pConn.Close()
	return empty
}

func (t *muxTCPPacketConn) readFromSelect(ctx context.Context, deadlineCh <-chan time.Time, notify <-chan struct{}, b []byte) (int, net.Addr, error) {
	select {
	case pkt := <-t.recvChan:
		if pkt.err != nil {
			return 0, pkt.rAddr, pkt.err
		}
		if cap(b) < len(pkt.data) {
			return 0, pkt.rAddr, io.ErrShortBuffer
		}
		n := copy(b, pkt.data)
		return n, pkt.rAddr, nil
	case <-t.closedChan:
		return 0, nil, io.ErrClosedPipe
	case <-ctx.Done():
		return 0, nil, io.ErrClosedPipe
	case <-deadlineCh:
		return 0, nil, os.ErrDeadlineExceeded
	case <-notify:
		return 0, nil, errTCPReadDeadlineReset
	}
}

var errTCPReadDeadlineReset = errors.New("tcp read deadline reset")

func (t *muxTCPPacketConn) writeTo(buf []byte, rAddr net.Addr) (int, error) {
	if rAddr == nil {
		return 0, io.ErrClosedPipe
	}
	t.mu.Lock()
	pConn, ok := t.conns[rAddr.String()]
	t.mu.Unlock()
	if !ok {
		return 0, io.ErrClosedPipe
	}
	return pConn.writePacket(buf)
}

func (t *muxTCPPacketConn) setWriteDeadline(d time.Time) error {
	t.mu.Lock()
	conns := make([]*priorityTCPConn, 0, len(t.conns))
	for _, c := range t.conns {
		conns = append(conns, c)
	}
	t.mu.Unlock()
	var firstErr error
	for _, c := range conns {
		if err := c.conn.SetWriteDeadline(d); err != nil && firstErr == nil {
			firstErr = err
		}
	}
	return firstErr
}

func (t *muxTCPPacketConn) LocalAddr() net.Addr {
	return t.params.localAddr
}

func (t *muxTCPPacketConn) Close() error {
	var conns []*priorityTCPConn
	t.closeOnce.Do(func() {
		close(t.closedChan)
		t.mu.Lock()
		if t.aliveTimer != nil {
			t.aliveTimer.Stop()
			t.aliveTimer = nil
		}
		for k, c := range t.conns {
			conns = append(conns, c)
			delete(t.conns, k)
		}
		t.mu.Unlock()
	})
	for _, c := range conns {
		_ = c.Close()
	}
	t.wg.Wait()
	return nil
}

// sharedTCPPacketConn gives each ICE candidate handle an independent read context
// and refcounts the underlying muxTCPPacketConn so duplicate-candidate cleanup
// does not tear down the live transport.
type sharedTCPPacketConn struct {
	mux        *TCPMux
	ufrag      string
	isIPv6     bool
	key        string
	underlying *muxTCPPacketConn
	ctx        context.Context
	cancel     context.CancelFunc
	closeOnce  sync.Once

	deadlineMu     sync.Mutex
	readDeadline   time.Time
	deadlineNotify chan struct{}
}

func newSharedTCPPacketConn(mux *TCPMux, ufrag string, isIPv6 bool, key string, u *muxTCPPacketConn) *sharedTCPPacketConn {
	ctx, cancel := context.WithCancel(context.Background())
	return &sharedTCPPacketConn{
		mux:            mux,
		ufrag:          ufrag,
		isIPv6:         isIPv6,
		key:            key,
		underlying:     u,
		ctx:            ctx,
		cancel:         cancel,
		deadlineNotify: make(chan struct{}),
	}
}

func (s *sharedTCPPacketConn) ReadFrom(b []byte) (int, net.Addr, error) {
	for {
		if s.ctx.Err() != nil {
			return 0, nil, io.ErrClosedPipe
		}
		s.deadlineMu.Lock()
		deadline := s.readDeadline
		notify := s.deadlineNotify
		s.deadlineMu.Unlock()

		var deadlineCh <-chan time.Time
		var timer *time.Timer
		if !deadline.IsZero() {
			remaining := time.Until(deadline)
			if remaining <= 0 {
				return 0, nil, os.ErrDeadlineExceeded
			}
			timer = time.NewTimer(remaining)
			deadlineCh = timer.C
		}

		n, addr, err := s.underlying.readFromSelect(s.ctx, deadlineCh, notify, b)
		if timer != nil {
			timer.Stop()
		}
		if errors.Is(err, errTCPReadDeadlineReset) {
			continue
		}
		return n, addr, err
	}
}

func (s *sharedTCPPacketConn) WriteTo(b []byte, addr net.Addr) (int, error) {
	if s.ctx.Err() != nil {
		return 0, io.ErrClosedPipe
	}
	return s.underlying.writeTo(b, addr)
}

func (s *sharedTCPPacketConn) LocalAddr() net.Addr {
	return s.underlying.LocalAddr()
}

func (s *sharedTCPPacketConn) SetReadDeadline(t time.Time) error {
	if s.ctx.Err() != nil {
		return io.ErrClosedPipe
	}
	s.deadlineMu.Lock()
	s.readDeadline = t
	close(s.deadlineNotify)
	s.deadlineNotify = make(chan struct{})
	s.deadlineMu.Unlock()
	return nil
}

func (s *sharedTCPPacketConn) SetWriteDeadline(t time.Time) error {
	if s.ctx.Err() != nil {
		return io.ErrClosedPipe
	}
	return s.underlying.setWriteDeadline(t)
}

func (s *sharedTCPPacketConn) SetDeadline(t time.Time) error {
	if err := s.SetReadDeadline(t); err != nil {
		return err
	}
	return s.SetWriteDeadline(t)
}

func (s *sharedTCPPacketConn) Close() error {
	var err error
	s.closeOnce.Do(func() {
		s.cancel()
		err = s.mux.releaseHandle(s.ufrag, s.isIPv6, s.key, s.underlying)
	})
	return err
}

// priorityTCPConn serializes RFC 4571 framed writes on a single goroutine with
// strict priority for STUN/DTLS/SRTCP/Audio over video, dropping overflowing
// video packets before framing while propagating real TCP socket errors.
type priorityTCPConn struct {
	conn        net.Conn
	loCapBytes  int64
	hiCapPkts   int
	audioPT     atomic.Int32
	queuedBytes atomic.Int64
	dropped     atomic.Uint64

	mu          sync.Mutex
	closed      bool
	writeErr    error
	hiQueue     [][]byte
	loQueue     [][]byte
	loBytes     int64
	totalBytes  int64
	notify      chan struct{}
	done        chan struct{}
}

func newPriorityTCPConn(conn net.Conn, loCapBytes, hiCapPkts int, audioPT int32) *priorityTCPConn {
	p := &priorityTCPConn{
		conn:       conn,
		loCapBytes: int64(loCapBytes),
		hiCapPkts:  hiCapPkts,
		notify:     make(chan struct{}, 1),
		done:       make(chan struct{}),
	}
	p.audioPT.Store(audioPT)
	go p.writeLoop()
	return p
}

func (p *priorityTCPConn) isClosed() bool {
	p.mu.Lock()
	closed := p.closed
	p.mu.Unlock()
	return closed
}

func isHighPriorityTCPPacket(payload []byte, audioPT int32) bool {
	if len(payload) == 0 {
		return false
	}
	first := payload[0]
	// RFC 7983 demultiplexing: STUN (0..3) and DTLS/SCTP (20..63).
	if first < 4 || (first >= 20 && first <= 63) {
		return true
	}
	// RTP / RTCP (128..191).
	if first >= 128 && first <= 191 && len(payload) >= 2 {
		pt := payload[1] & 0x7f
		// RFC 5761: SRTCP packet types 192..223 map to 64..95 after masking bit 7.
		if pt >= 64 && pt <= 95 {
			return true
		}
		if audioPT >= 0 && int32(pt) == audioPT {
			return true
		}
	}
	return false
}

func frameRFC4571(payload []byte) []byte {
	frame := make([]byte, 2+len(payload))
	binary.BigEndian.PutUint16(frame[:2], uint16(len(payload)))
	copy(frame[2:], payload)
	return frame
}

func (p *priorityTCPConn) writePacket(payload []byte) (int, error) {
	if len(payload) == 0 {
		return 0, nil
	}
	if len(payload) > maxTCPStreamingPacketBytes {
		return 0, io.ErrShortBuffer
	}
	high := isHighPriorityTCPPacket(payload, p.audioPT.Load())

	p.mu.Lock()
	if p.closed {
		err := p.writeErr
		p.mu.Unlock()
		if err == nil {
			err = io.ErrClosedPipe
		}
		return 0, err
	}
	if high {
		if len(p.hiQueue) >= p.hiCapPkts {
			p.mu.Unlock()
			return len(payload), nil
		}
		frame := frameRFC4571(payload)
		p.hiQueue = append(p.hiQueue, frame)
		p.totalBytes += int64(len(frame))
		p.queuedBytes.Store(p.totalBytes)
	} else {
		frameLen := int64(2 + len(payload))
		if p.loBytes+frameLen > p.loCapBytes {
			p.dropped.Add(1)
			p.mu.Unlock()
			return len(payload), nil
		}
		frame := frameRFC4571(payload)
		p.loQueue = append(p.loQueue, frame)
		p.loBytes += frameLen
		p.totalBytes += frameLen
		p.queuedBytes.Store(p.totalBytes)
	}
	select {
	case p.notify <- struct{}{}:
	default:
	}
	p.mu.Unlock()
	return len(payload), nil
}

func (p *priorityTCPConn) writeLoop() {
	defer close(p.done)
	for {
		p.mu.Lock()
		var frame []byte
		if len(p.hiQueue) > 0 {
			frame = p.hiQueue[0]
			p.hiQueue[0] = nil
			p.hiQueue = p.hiQueue[1:]
			if len(p.hiQueue) == 0 {
				if cap(p.hiQueue) > 1024 {
					p.hiQueue = nil
				} else {
					p.hiQueue = p.hiQueue[:0]
				}
			}
		} else if len(p.loQueue) > 0 {
			frame = p.loQueue[0]
			p.loQueue[0] = nil
			p.loQueue = p.loQueue[1:]
			p.loBytes -= int64(len(frame))
			if len(p.loQueue) == 0 {
				if cap(p.loQueue) > 1024 {
					p.loQueue = nil
				} else {
					p.loQueue = p.loQueue[:0]
				}
			}
		} else if p.closed {
			p.mu.Unlock()
			return
		} else {
			p.mu.Unlock()
			<-p.notify
			continue
		}
		p.mu.Unlock()

		err := writeFull(p.conn, frame)
		p.mu.Lock()
		if !p.closed {
			p.totalBytes -= int64(len(frame))
			if p.totalBytes < 0 {
				p.totalBytes = 0
			}
			p.queuedBytes.Store(p.totalBytes)
		}
		if err != nil {
			if p.writeErr == nil {
				p.writeErr = err
			}
			p.closed = true
			p.hiQueue = nil
			p.loQueue = nil
			p.loBytes = 0
			p.totalBytes = 0
			p.queuedBytes.Store(0)
			p.mu.Unlock()
			_ = p.conn.Close()
			return
		}
		p.mu.Unlock()
	}
}

func (p *priorityTCPConn) Close() error {
	p.mu.Lock()
	if !p.closed {
		p.closed = true
		p.hiQueue = nil
		p.loQueue = nil
		p.loBytes = 0
		p.totalBytes = 0
		p.queuedBytes.Store(0)
		select {
		case p.notify <- struct{}{}:
		default:
		}
	}
	p.mu.Unlock()
	err := p.conn.Close()
	<-p.done
	return err
}

func writeFull(conn net.Conn, data []byte) error {
	for len(data) > 0 {
		n, err := conn.Write(data)
		if err != nil {
			return err
		}
		if n <= 0 {
			return io.ErrShortWrite
		}
		data = data[n:]
	}
	return nil
}

func readRFC4571Packet(conn net.Conn, buf []byte) (int, error) {
	var header [2]byte
	if _, err := io.ReadFull(conn, header[:]); err != nil {
		return 0, err
	}
	length := int(binary.BigEndian.Uint16(header[:]))
	if length > cap(buf) {
		return length, io.ErrShortBuffer
	}
	if _, err := io.ReadFull(conn, buf[:length]); err != nil {
		return 0, err
	}
	return length, nil
}
