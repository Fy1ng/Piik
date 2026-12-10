import { afterEach, describe, expect, test, vi } from "vitest";
import { act, createElement } from "react";
import { createRoot } from "react-dom/client";
import { protectFormComposition } from "../src/client/ui/shortcut-key";
import { WatchPlayer } from "../src/client/channel/watch-playback";
import { useChannel } from "../src/client/channel/use-channel";
import { ChannelSession } from "../src/client/channel/session";
import type { ChannelController } from "../src/client/channel/types";
import type { WatchMedia } from "../src/client/channel/watch-media";

describe("Tier 1B frontend hygiene regressions", () => {
  afterEach(() => vi.unstubAllGlobals());
  const stubBrowserGlobals = () => {
    const location = { hash: "", pathname: "/", search: "", origin: "https://friends.example", href: "https://friends.example/" };
    const localStorage = { getItem: () => null, setItem: () => {}, removeItem: () => {} };
    const history = { state: null, replaceState: vi.fn(), pushState: vi.fn() };
    vi.stubGlobal("location", location);
    vi.stubGlobal("localStorage", localStorage);
    vi.stubGlobal("sessionStorage", localStorage);
    vi.stubGlobal("history", history);
    return { location, localStorage, history };
  };
  test("protectFormComposition blocks Enter and Escape during IME composition including Safari keyCode 229", () => {
    const cases: Array<{ key: string; isComposing: boolean; keyCode: number; blocked: boolean }> = [
      { key: "Enter", isComposing: true, keyCode: 13, blocked: true },
      { key: "Enter", isComposing: false, keyCode: 229, blocked: true },
      { key: "Escape", isComposing: true, keyCode: 27, blocked: true },
      { key: "Escape", isComposing: false, keyCode: 229, blocked: true },
      { key: "Enter", isComposing: false, keyCode: 13, blocked: false },
      { key: "Escape", isComposing: false, keyCode: 27, blocked: false },
      { key: "a", isComposing: true, keyCode: 229, blocked: false },
    ];
    for (const item of cases) {
      const preventDefault = vi.fn();
      protectFormComposition({
        key: item.key,
        nativeEvent: { isComposing: item.isComposing, keyCode: item.keyCode },
        preventDefault,
      });
      expect(preventDefault).toHaveBeenCalledTimes(item.blocked ? 1 : 0);
    }
  });

  test("WatchPlayer.presentation returns a stable frozen external presentation when media has none", () => {
    const media = {
      presentation: undefined,
      listen: () => () => {},
      readState: () => ({ position: 0, paused: true, rate: 1, readyState: 0, ended: false, duration: null }),
      apply: async () => {},
      close: () => {},
    } as unknown as WatchMedia;
    const player = new WatchPlayer("room-1", false, media, () => {});
    try {
      const first = player.presentation;
      const second = player.presentation;
      expect(first).toBe(second);
      expect(first).toEqual({ kind: "external" });
      expect(Object.isFrozen(first)).toBe(true);
    } finally {
      player.close();
    }
  });

  test("ChannelSession.close clears session-scoped room, reaction, playback, and open-failure view state", () => {
    stubBrowserGlobals();
    const session = new ChannelSession();
    try {
      const internals = session as unknown as {
        patch(next: Record<string, unknown>): void;
        readers: Map<string, unknown>;
        historyOwner: string | undefined;
      };
      internals.readers.set("room-1", {});
      internals.historyOwner = "identity-1";
      internals.patch({
        connection: "connected",
        messagesByRoom: { "room-1": [] },
        historyByRoom: { "room-1": { hasMore: true, atLatest: true } },
        historyChangesByRoom: { "room-1": { clearedThrough: 1, deleted: new Set() } },
        readByRoom: { "room-1": 5 },
        sourceReactions: new Map([["screen:1", { source: { kind: "screen", id: "1" }, revision: 1, counts: {} }]]),
        voicePlaybackByUser: new Map([["user-1", { volume: 0.5, muted: false }]]),
        roomOpenFailures: new Map([["room-1", { code: "storage_busy" }]]),
      });

      session.close();
      const after = session.getSnapshot();
      expect(after.connection).toBe("closed");
      expect(after.messagesByRoom).toEqual({});
      expect(after.historyByRoom).toEqual({});
      expect(after.historyChangesByRoom).toEqual({});
      expect(after.readByRoom).toEqual({});
      expect(after.sourceReactions.size).toBe(0);
      expect(after.voicePlaybackByUser.size).toBe(0);
      expect(after.roomOpenFailures.size).toBe(0);
      expect(internals.readers.size).toBe(0);
      expect(internals.historyOwner).toBeUndefined();
    } finally {
      session.close();
    }
  });

  test("useChannel clearError dismisses manualError from domain_restore_unconfirmed without auto-reconnecting", async () => {
    const { location, localStorage } = stubBrowserGlobals();
    const view = Object.assign(new EventTarget(), {
      HTMLIFrameElement: class {},
      location,
      localStorage,
    });
    const doc = Object.assign(new EventTarget(), {
      nodeType: 9, defaultView: view, activeElement: null, visibilityState: "visible",
    });
    vi.stubGlobal("window", Object.assign(view, { document: doc }));
    vi.stubGlobal("document", doc);
    vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);

    const initial = new ChannelSession();
    vi.spyOn(initial, "start").mockImplementation(() => {});
    vi.spyOn(initial, "close").mockImplementation(() => {});
    const clearSessionError = vi.spyOn(initial, "clearError");
    vi.spyOn(initial, "withDomainBackup").mockImplementation(async work => work());
    vi.spyOn(initial, "prepareDomainRestore").mockResolvedValue({
      account: { roomId: "" },
      identity: { channelId: "c", userId: "u", credential: "cred" },
      submit: async () => { throw new Error("domain_restore_unconfirmed"); },
    } as unknown as Awaited<ReturnType<ChannelSession["prepareDomainRestore"]>>);

    const root = createRoot(Object.assign(new EventTarget(), {
      nodeType: 1, tagName: "DIV", ownerDocument: doc,
    }) as unknown as HTMLElement);
    let controller!: ChannelController;
    function Harness() {
      controller = useChannel(initial);
      return null;
    }

    try {
      await act(async () => { root.render(createElement(Harness)); });
      const initialClear = controller.clearError;
      let caught: unknown;
      await act(async () => {
        try {
          await controller.restoreDomainBackup(new File([], "backup.json"));
        } catch (error) {
          caught = error;
        }
      });
      expect(caught).toBeInstanceOf(Error);
      expect((caught as Error).message).toBe("domain_restore_unconfirmed");
      expect(controller.error).toBe("domain_restore_unconfirmed");
      expect(controller.clearError).toBe(initialClear);

      await act(async () => { controller.clearError(); });
      expect(controller.error).toBeNull();
      expect(clearSessionError).toHaveBeenCalledTimes(1);
    } finally {
      await act(async () => { root.unmount(); });
      vi.unstubAllGlobals();
    }
  });
});
