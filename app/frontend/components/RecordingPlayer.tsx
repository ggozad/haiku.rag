"use client";

import { useEffect, useRef, useState } from "react";
import {
	mediaFragment,
	type Original,
	originalUrl,
	type Span,
} from "@/lib/grounding";

// A recording played from its stored original, over `span` when given. A
// failed load whose original changed calls `onStale` once. Callers key it by
// the original's SHA-256, so a refreshed original plays with fresh state.
export default function RecordingPlayer({
	source,
	documentId,
	original,
	span,
	onStale,
}: {
	source: string;
	documentId: string;
	original: Original & { recording: NonNullable<Original["recording"]> };
	span: Span | null;
	onStale: () => void;
}) {
	const { type, video } = original.recording;
	const url = originalUrl(source, documentId, original.sha256);
	const [playable, setPlayable] = useState<boolean | null>(null);
	const [failed, setFailed] = useState(false);
	const staled = useRef(false);
	const probing = useRef(false);

	useEffect(() => {
		const element = document.createElement(video ? "video" : "audio");
		setPlayable(element.canPlayType(type) !== "");
	}, [type, video]);

	async function failedToLoad() {
		if (probing.current) return;
		probing.current = true;
		try {
			const res = await fetch(url, { headers: { Range: "bytes=0-0" } });
			if (res.status === 409 && !staled.current) {
				staled.current = true;
				onStale();
				return;
			}
		} catch {
		} finally {
			probing.current = false;
		}
		setFailed(true);
	}

	if (playable === null) return null;
	if (!playable || failed)
		return (
			<p className="text-sm text-muted-foreground">
				This browser cannot play {type}.{" "}
				<a className="underline" href={url} download>
					Download the recording
				</a>
			</p>
		);
	const Media = video ? "video" : "audio";
	return (
		<Media
			aria-label="Recording"
			className="w-full"
			controls
			src={`${url}${mediaFragment(span)}`}
			onError={failedToLoad}
		/>
	);
}
