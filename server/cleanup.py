"""Optional AI clean-up of lip-reading transcripts with Claude.

Lip reading confuses sounds that look alike on the lips (p/b/m, f/v,
t/d/n, k/g...), so raw transcripts contain plausible-looking but wrong words.
Claude rewrites each line into the most likely intended sentence, using the
previous lines as context.

Turned on when Claude credentials are available: `ant auth login`, or the
ANTHROPIC_API_KEY environment variable. LIPREAD_CLEANUP=0 turns it off.
"""

from __future__ import annotations

import os

MODEL = os.environ.get("LIPREAD_CLEANUP_MODEL", "claude-opus-5-6")
EFFORT = os.environ.get("LIPREAD_CLEANUP_EFFORT", "low")  # short task; low keeps it quick

SYSTEM = """You correct transcripts produced by an automatic lip-reading model (visual speech \
recognition, no audio). The model sees only mouth movements, so its errors are words that look \
the same on the lips as the real ones: p/b/m, f/v, th, t/d/n/l, s/z, k/g/ng, ch/j/sh, w/r/oo, and \
vowels that differ only in sound. It also splits or merges words, spells numbers and letters as \
digits (e.g. "k7" for "k seven") and sometimes outputs fluent text with the wrong words.

Given the newest line and, for context, the lines just before it, reply with the sentence the \
speaker most likely said: keep words that already make sense, replace words that don't with \
words that look the same on the lips and fit the context, and fix spacing. Keep the speaker's \
meaning and length; never add new ideas, commentary or punctuation flourishes. If the line \
already makes sense, or is too garbled to recover, return it unchanged.

Reply with only the corrected line, no quotes and no explanation."""


class Cleaner:
    def __init__(self) -> None:
        self.client = None
        self.error: str | None = None
        if os.environ.get("LIPREAD_CLEANUP", "1") == "0":
            self.error = "turned off (LIPREAD_CLEANUP=0)"
            return
        import anthropic
        client = anthropic.Anthropic()  # ANTHROPIC_API_KEY, or an `ant auth login` profile
        # Check the credentials once with a token count (free) so the app only
        # offers clean-up when it can work.
        try:
            client.messages.count_tokens(model=MODEL, messages=[{"role": "user", "content": "hi"}])
        except TypeError:  # the SDK found no credentials at all
            self.error = "no Claude credentials: run `ant auth login` or set ANTHROPIC_API_KEY, then restart"
            return
        except anthropic.AuthenticationError:
            self.error = "Claude credentials were rejected: run `ant auth login` again or check ANTHROPIC_API_KEY"
            return
        except anthropic.APIConnectionError:
            pass  # offline right now; try anyway when asked
        except anthropic.APIStatusError as err:
            self.error = f"Claude API error {err.status_code}: {err.message}"
            return
        self.client = client

    @property
    def available(self) -> bool:
        return self.client is not None

    def status(self) -> dict:
        return {"available": self.available, "model": MODEL if self.available else None, "error": self.error}

    def clean(self, text: str, context: list[str]) -> str:
        """Return the corrected line, or `text` unchanged if Claude declines."""
        import anthropic

        text = text.strip()
        if not text or not self.client:
            return text
        prior = "\n".join(f"- {c}" for c in context[-5:] if c.strip()) or "(none)"
        prompt = f"Previous lines:\n{prior}\n\nNewest line to correct:\n{text}"
        try:
            response = self.client.beta.messages.create(
                model=MODEL,
                max_tokens=2000,
                system=SYSTEM,
                output_config={"effort": EFFORT},
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",  # if the model declines, the API retries on a fallback model
                messages=[{"role": "user", "content": prompt}],
            )
        except (anthropic.AuthenticationError, TypeError):
            self.client, self.error = None, "Claude credentials missing or rejected: run `ant auth login` or set ANTHROPIC_API_KEY"
            raise
        if response.stop_reason in ("refusal", "max_tokens"):
            return text
        out = "".join(b.text for b in response.content if b.type == "text").strip().strip('"').strip()
        # Guard against chatty replies: a correction should be about as long as the input.
        if not out or "\n" in out or len(out) > 3 * len(text) + 40:
            return text
        return out
