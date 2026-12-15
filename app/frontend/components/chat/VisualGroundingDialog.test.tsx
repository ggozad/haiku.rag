/** @vitest-environment jsdom */
import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { Citation } from "@/lib/chat";
import VisualGroundingDialog from "./VisualGroundingDialog";

vi.mock("@/lib/pdf", () => ({ openPdf: vi.fn() }));

const grounding = {
	source: "alpha",
	document_id: "d1",
	original: {
		sha256: "s",
		pdf: false,
		recording: { type: "video/mp4", video: true },
	},
	pages: [],
	span: { start: 2, end: null },
	message: null,
};

function cited(fields: Partial<Citation>): Citation {
	return {
		index: 1,
		document_id: "d1",
		chunk_id: "c1",
		document_uri: "test://talk",
		document_title: "Talk",
		content: "Hello there.",
		source: "alpha",
		page_numbers: [],
		headings: null,
		...fields,
	};
}

async function playing(citation: Citation): Promise<string | null> {
	render(<VisualGroundingDialog citation={citation} onClose={() => {}} />);
	return (await screen.findByLabelText("Recording")).getAttribute("src");
}

beforeEach(() => {
	vi.spyOn(HTMLMediaElement.prototype, "canPlayType").mockReturnValue("maybe");
	vi.stubGlobal(
		"fetch",
		vi.fn(async () => Response.json(grounding)),
	);
});

afterEach(() => {
	cleanup();
	vi.restoreAllMocks();
	vi.unstubAllGlobals();
});

describe("VisualGroundingDialog", () => {
	it("plays a speech citation over the time range the model saw", async () => {
		expect(
			await playing(
				cited({ time_range: [0, 9], doc_item_refs: ["#/texts/0"] }),
			),
		).toMatch(/#t=0,9$/);
	});

	it("opens a citation of frames only at its time", async () => {
		expect(
			await playing(
				cited({ time_range: [2, 2.001], doc_item_refs: ["#/pictures/0"] }),
			),
		).toMatch(/#t=2$/);
	});

	it("plays a frame hit with speech around it over its whole range", async () => {
		expect(
			await playing(
				cited({
					time_range: [0, 9],
					doc_item_refs: ["#/pictures/0", "#/texts/0"],
				}),
			),
		).toMatch(/#t=0,9$/);
	});

	it("plays the grounding's span for a citation without a time range", async () => {
		expect(await playing(cited({ doc_item_refs: ["#/texts/0"] }))).toMatch(
			/#t=2$/,
		);
	});
});
