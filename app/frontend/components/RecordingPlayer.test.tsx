/** @vitest-environment jsdom */
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import RecordingPlayer from "./RecordingPlayer";

const video = {
	sha256: "s",
	pdf: false,
	recording: { type: "video/mp4", video: true },
};
const audio = {
	sha256: "s",
	pdf: false,
	recording: { type: "audio/mpeg", video: false },
};
const URL = "/api/backend/api/inspect/alpha/documents/d1/original?sha256=s";

beforeEach(() => {
	vi.spyOn(HTMLMediaElement.prototype, "canPlayType").mockReturnValue("maybe");
});

afterEach(() => {
	cleanup();
	vi.restoreAllMocks();
	vi.unstubAllGlobals();
});

function player(props: Partial<Parameters<typeof RecordingPlayer>[0]> = {}) {
	return render(
		<RecordingPlayer
			source="alpha"
			documentId="d1"
			original={video}
			span={null}
			onStale={() => {}}
			{...props}
		/>,
	);
}

describe("RecordingPlayer", () => {
	it("plays a video from its original, whole", async () => {
		player();

		const element = await screen.findByLabelText("Recording");
		expect(element.tagName).toBe("VIDEO");
		expect(element.getAttribute("src")).toBe(URL);
		expect(element.hasAttribute("controls")).toBe(true);
		expect(element.hasAttribute("autoplay")).toBe(false);
	});

	it("plays audio in an audio element, over its span", async () => {
		player({ original: audio, span: { start: 4, end: 9 } });

		const element = await screen.findByLabelText("Recording");
		expect(element.tagName).toBe("AUDIO");
		expect(element.getAttribute("src")).toBe(`${URL}#t=4,9`);
	});

	it("opens a span without an end at its start", async () => {
		player({ span: { start: 2, end: null } });

		const element = await screen.findByLabelText("Recording");
		expect(element.getAttribute("src")).toBe(`${URL}#t=2`);
	});

	it("says when the browser cannot play the recording's type", async () => {
		vi.mocked(HTMLMediaElement.prototype.canPlayType).mockReturnValue("");
		player({
			original: {
				...video,
				recording: { type: "video/x-msvideo", video: true },
			},
		});

		await screen.findByText("This browser cannot play video/x-msvideo.");
		expect(
			screen
				.getByRole("link", { name: "Download the recording" })
				.getAttribute("href"),
		).toBe(URL);
		expect(screen.queryByLabelText("Recording")).toBeNull();
	});

	it("reads again once when the original changed", async () => {
		const fetched = vi.fn(async () => new Response(null, { status: 409 }));
		vi.stubGlobal("fetch", fetched);
		const onStale = vi.fn();
		player({ onStale });

		fireEvent.error(await screen.findByLabelText("Recording"));
		await vi.waitFor(() => expect(onStale).toHaveBeenCalledTimes(1));
		expect(fetched).toHaveBeenCalledWith(URL, {
			headers: { Range: "bytes=0-0" },
		});

		fireEvent.error(screen.getByLabelText("Recording"));
		await screen.findByText("This browser cannot play video/mp4.");
		expect(onStale).toHaveBeenCalledTimes(1);
	});

	it("says when the recording fails for another reason", async () => {
		vi.stubGlobal(
			"fetch",
			vi.fn(async () => new Response(new Uint8Array([0]), { status: 206 })),
		);
		const onStale = vi.fn();
		player({ onStale });

		fireEvent.error(await screen.findByLabelText("Recording"));

		await screen.findByText("This browser cannot play video/mp4.");
		expect(onStale).not.toHaveBeenCalled();
	});

	it("says when the check of a failed recording fails too", async () => {
		vi.stubGlobal(
			"fetch",
			vi.fn(async () => {
				throw new Error("offline");
			}),
		);
		player();

		fireEvent.error(await screen.findByLabelText("Recording"));

		await screen.findByText("This browser cannot play video/mp4.");
	});
});
