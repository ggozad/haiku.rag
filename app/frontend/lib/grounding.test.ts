import { describe, expect, it } from "vitest";
import {
	boxStyle,
	citationSpan,
	mediaFragment,
	originalUrl,
	pageBoxesUrl,
	pageImageUrl,
	withBoxes,
} from "./grounding";

describe("boxStyle", () => {
	it("places a bottom-left box as top-left percentages of the page", () => {
		expect(boxStyle({ l: 61.2, t: 712.8, r: 306, b: 633.6 }, 612, 792)).toEqual(
			{ left: "10%", top: "10%", width: "40%", height: "10%" },
		);
	});

	it("places a box on a page the original turns sideways", () => {
		expect(boxStyle({ l: 79.2, t: 550.8, r: 396, b: 367.2 }, 792, 612)).toEqual(
			{ left: "10%", top: "10%", width: "40%", height: "30%" },
		);
	});

	it("takes a box whatever order its edges come in", () => {
		expect(boxStyle({ l: 306, t: 633.6, r: 61.2, b: 712.8 }, 612, 792)).toEqual(
			{ left: "10%", top: "10%", width: "40%", height: "10%" },
		);
	});
});

describe("withBoxes", () => {
	it("draws the boxes of the pages it is given on the document's pages", () => {
		const box = { l: 1, t: 2, r: 3, b: 0, matched: true };
		expect(
			withBoxes(
				[
					{ page: 1, width: 10, height: 20 },
					{ page: 2, width: 10, height: 20 },
				],
				[{ page: 2, width: 10, height: 20, boxes: [box] }],
			),
		).toEqual([
			{ page: 1, width: 10, height: 20, boxes: [] },
			{ page: 2, width: 10, height: 20, boxes: [box] },
		]);
	});
});

describe("original URLs", () => {
	it("address the original and its pages by database, document and SHA-256", () => {
		expect(originalUrl("my db", "doc/1", "abc")).toBe(
			"/api/backend/api/inspect/my%20db/documents/doc%2F1/original?sha256=abc",
		);
		expect(pageImageUrl("my db", "doc/1", 3, "abc")).toBe(
			"/api/backend/api/inspect/my%20db/documents/doc%2F1/pages/3?sha256=abc",
		);
		expect(pageBoxesUrl("my db", "doc/1", 3)).toBe(
			"/api/backend/api/inspect/my%20db/documents/doc%2F1/pages/3/boxes",
		);
	});
});

describe("mediaFragment", () => {
	it("plays a span from its start to its end", () => {
		expect(mediaFragment({ start: 4, end: 10.5 })).toBe("#t=4,10.5");
	});

	it("opens a span without an end at its start", () => {
		expect(mediaFragment({ start: 2, end: null })).toBe("#t=2");
	});

	it("plays the whole recording without a span", () => {
		expect(mediaFragment(null)).toBe("");
	});
});

describe("citationSpan", () => {
	it("plays a citation's time range", () => {
		expect(citationSpan([4, 4.5], ["#/texts/1"])).toEqual({
			start: 4,
			end: 4.5,
		});
	});

	it("opens a citation of frames only at its start", () => {
		expect(citationSpan([2, 2.001], ["#/pictures/0", "#/frames/2.5"])).toEqual({
			start: 2,
			end: null,
		});
	});

	it("plays a frame hit with speech around it whole", () => {
		expect(citationSpan([0, 9], ["#/pictures/0", "#/texts/0"])).toEqual({
			start: 0,
			end: 9,
		});
	});

	it("leaves a citation without a time range to its grounding", () => {
		expect(citationSpan(null, ["#/texts/0"])).toBeUndefined();
		expect(citationSpan(undefined, undefined)).toBeUndefined();
	});
});
