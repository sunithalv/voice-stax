# This file helps bridge the gap between the LLM worker thread and the asyncio event loop.
import asyncio
import re


class SentenceChunker:
    """Turns streamed text into speakable chunks."""
    _END = re.compile(r'([.!?।॥]+["\')\]]*\s+|\n+)')
    FIRST_MIN, LATER_MIN = 25, 60      # short first chunk = early audio
    _CLAUSE = re.compile(r'[,;:]\s+')
    FIRST_CLAUSE_MIN = 40   # first chunk may end at a comma once it is this long

    def __init__(self):
        self.buf, self.first = "", True

    def feed(self, text: str) -> list[str]:
        self.buf += text
        out = []
        while True:
            min_len = self.FIRST_MIN if self.first else self.LATER_MIN
            cut = next((m.end() for m in self._END.finditer(self.buf)
                        if m.end() >= min_len), None)
            
            if self.first:
                clause = next((m.end() for m in self._CLAUSE.finditer(self.buf)
                               if m.end() >= self.FIRST_CLAUSE_MIN), None)
                if clause is not None and (cut is None or clause < cut):
                    cut = clause
                    
            if cut is None:
                break
            out.append(self.buf[:cut].strip())
            self.buf = self.buf[cut:]
            self.first = False
        return out

    def flush(self) -> list[str]:
        rest, self.buf = self.buf.strip(), ""
        return [rest] if rest else []


class ResponseStreamer:
    """
    Feed raw LLM text, get speakable text back.
    - Plain text before the first '{' (e.g. hold phrases) is speakable at once.
    - Inside the JSON, only the decoded value of "response" is speakable.
    """
    _KEY = re.compile(r'"response"\s*:\s*"')
    _ESC = {"n": "\n", "t": "\t", "r": "\r", '"': '"', "\\": "\\", "/": "/"}

    def __init__(self):
        self.state, self.head = "pre", ""
        self._esc, self._uni = False, None

    def feed(self, token: str) -> str:
        out = []
        for ch in token:
            if self.state == "pre":
                if ch == "{":
                    out.append("\n")   # boundary after hold phrase / plain text
                    self.state, self.head = "head", "{"
                else:
                    out.append(ch)
            elif self.state == "head":
                self.head += ch
                if self._KEY.search(self.head):
                    self.state = "value"
            elif self.state == "value":
                if self._uni is not None:
                    self._uni += ch
                    if len(self._uni) == 4:
                        try:
                            out.append(chr(int(self._uni, 16)))
                        except ValueError:
                            pass
                        self._uni = None
                elif self._esc:
                    self._esc = False
                    if ch == "u":
                        self._uni = ""
                    else:
                        out.append(self._ESC.get(ch, ch))
                elif ch == "\\":
                    self._esc = True
                elif ch == '"':
                    self.state = "done"
                else:
                    out.append(ch)
        return "".join(out)

class SpeechSink:
    def __init__(self, loop, transform=None):
        self.loop = loop
        self.queue: asyncio.Queue = asyncio.Queue()
        self.pushed = False
        self._closed = False
        self._transform = transform or (lambda s: s)
        self._streamer = ResponseStreamer()
        self._chunker = SentenceChunker()

    def _emit(self, s: str, threadsafe: bool) -> None:
        s = self._transform(s)
        if not s or not s.strip():
            return
        self.pushed = True
        if threadsafe:
            self.loop.call_soon_threadsafe(self.queue.put_nowait, s)
        else:
            self.queue.put_nowait(s)

    def push_token(self, token: str) -> None:          # worker thread
        for s in self._chunker.feed(self._streamer.feed(token)):
            self._emit(s, True)

    def flush(self) -> None:                           # worker thread
        for s in self._chunker.flush():
            self._emit(s, True)

    def push_text(self, text: str) -> None:            # event loop
        self._emit(text, False)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self.queue.put_nowait(None)