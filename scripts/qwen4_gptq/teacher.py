"""Stream original BF16 expert tensors from the pinned Qwen checkpoint."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from http.client import IncompleteRead
import json
import re
import struct
from tempfile import TemporaryDirectory
from pathlib import Path
from time import sleep
from urllib.error import URLError
from urllib.request import Request, urlopen

from pack_qwen4_w3_experts import EXPERTS, HIDDEN, INTERMEDIATE
from pack_qwen4_w3_v3_layers import bf16_matrix
from qwen4_gptq.v3 import PREFIX


REVISION = "849378c8db0d4537b7c6731738147378729d8920"
ROOT = f"https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/{REVISION}/"
SHAPE = {"gu": (EXPERTS, 2 * INTERMEDIATE, HIDDEN), "down": (EXPERTS, HIDDEN, INTERMEDIATE)}
DOWNLOAD_CHUNK = 32 << 20


def read_range(shard, start, length):
    end = start + length - 1
    url = f"{ROOT}{shard}?ion_range={start}-{end}"
    request = Request(url, headers={"Range": f"bytes={start}-{end}"})
    for attempt in range(4):
        try:
            with urlopen(request, timeout=60) as response:
                expected = rf"bytes {start}-{end}/[0-9]+"
                if response.status != 206 or not re.fullmatch(expected, response.headers.get("Content-Range", "")):
                    raise OSError(f"Expected HTTP range {start}-{end} for {shard}")
                data = response.read(length + 1)
                if len(data) != length:
                    raise OSError(f"Truncated tensor range in {shard}")
                return data
        except (URLError, OSError, IncompleteRead):
            if attempt == 3:
                raise
            sleep(2 ** attempt)


class Teacher:
    def __init__(self, local, scratch):
        self.local = local
        self.scratch = scratch
        self.mapping = None
        self.headers = {}

    def fetch_tensor(self, name, shape, destination):
        if self.mapping is None:
            with urlopen(ROOT + "model.safetensors.index.json", timeout=60) as response:
                self.mapping = json.load(response)["weight_map"]
        shard = self.mapping[name]
        if shard not in self.headers:
            header_size, = struct.unpack("<Q", read_range(shard, 0, 8))
            if not 0 < header_size <= 100 << 20:
                raise ValueError(f"Invalid tensor header size in {shard}")
            self.headers[shard] = 8 + header_size, json.loads(read_range(shard, 8, header_size))
        data_start, header = self.headers[shard]
        spec = header[name]
        start, end = spec["data_offsets"]
        count = 2
        for dimension in shape:
            count *= dimension
        if spec["dtype"] != "BF16" or tuple(spec["shape"]) != shape or end - start != count:
            raise ValueError(f"Invalid BF16 tensor dimensions for {name}")
        with destination.open("xb") as output:
            for offset in range(start, end, DOWNLOAD_CHUNK):
                output.write(read_range(shard, data_start + offset, min(DOWNLOAD_CHUNK, end - offset)))

    @contextmanager
    def layer(self, layer):
        files = {part: self.local / f"teacher-layer-{layer}-{part}.bin" for part in SHAPE}
        with TemporaryDirectory(dir=self.scratch, prefix=f"teacher-{layer}-") as temporary:
            for part, projection in (("gu", "gate_up_proj"), ("down", "down_proj")):
                if not files[part].is_file():
                    files[part] = Path(temporary) / f"{part}.bin"
                    self.fetch_tensor(PREFIX.format(layer) + projection, SHAPE[part], files[part])
            yield tuple(files[part] for part in ("gu", "down"))

    def prefetch(self, layers):
        with ExitStack() as cleanup, ThreadPoolExecutor(max_workers=1) as transfer:
            def submit(layer):
                stage = cleanup.enter_context(ExitStack())
                return stage, transfer.submit(stage.enter_context, self.layer(layer))

            pending = submit(layers[0])
            for index, layer in enumerate(layers):
                stage, ready = pending
                files = ready.result()
                if index + 1 < len(layers):
                    pending = submit(layers[index + 1])
                with stage:
                    yield layer, files


def load_layer(files):
    return tuple(bf16_matrix(path, shape) for path, shape in zip(files, SHAPE.values(), strict=True))
