"""Load only the reviewed plot functions from the authors' pinned notebooks."""

import ast
from hashlib import sha256
import json
import numbers
import ssl
from pathlib import Path
from types import SimpleNamespace
from urllib.request import Request, urlopen

import networkx as nx
import numpy as np

REVISION = "adcacee559f840cb4b12538ef263cf959a241f04"
URL = f"https://raw.githubusercontent.com/higgs-neurips-23/HiGGs/{REVISION}/higgs/notepad_code"
NOTEBOOKS = {
    "sampled_vs_real_sbm.ipynb": "1723a631b6b99f564a96410b682a73fa4be26f8b5ae96a77bf63b351b1cdb88c",
    "sampled_vs_real.ipynb": "d3e7de8be3c99bcf707e7c3cd0555407415eca189f4b6df3cf03dbfc51dc6e5f",
}
# File, cell (zero-based), digest of each unmodified Python definition.
SBM, LARGE = NOTEBOOKS
FUNCTIONS = {
    "vis_big_graph": (SBM, 5, "451b19385fd6dcca4dc6cc03888941f931e7b1a5f8b5bf1d4035431d66a656d3"),
    "all_metric": (LARGE, 5, "2dd20dfb767dae499ce4d5516dc66132c03823e57cb5f0b32bd9cd0016c0941c"),
    "qqplot": (LARGE, 9, "aa148e7199e93c64c2e697bf8065418d02f6048facf24dcfea2438fcc33719e3"),
    "qq_plots_comms": (LARGE, 10, "8561f30da647cf6b0d21b065682b625090fbb5b6f07b46c71ed0929beba58ff5"),
    "vis_communities": (LARGE, 18, "70a8de489cb0e10d69c3c4b478fab64e863cb360e7b368ce1fb3f7ebe330ae25"),
}


def notebook(filename, folder):
    if folder is not None:
        data = (Path(folder) / filename).read_bytes()
    else:
        import certifi

        context = ssl.create_default_context(cafile=certifi.where())
        endpoint = "https://api.github.com/repos/higgs-neurips-23/HiGGs/contents/higgs/notepad_code"
        requests = [
            Request(f"{URL}/{filename}"),
            Request(f"{endpoint}/{filename}?ref={REVISION}",
                    headers={"Accept": "application/vnd.github.raw+json"}),
        ]
        for request in requests:
            try:
                with urlopen(request, context=context, timeout=35) as response:
                    data = response.read(1024 * 1024)
                break
            except OSError as exc:
                failure = exc
        else:
            raise RuntimeError(
                f"Cannot read {filename}. Use --notebooks with the pinned upstream directory."
            ) from failure
    if sha256(data).hexdigest() != NOTEBOOKS[filename]:
        raise ValueError(f"Unexpected notebook bytes for {filename} at {REVISION}")
    return ["".join(cell["source"]) for cell in json.loads(data)["cells"]]


def load_functions(folder=None):
    """Do not execute notebook imports, examples, training or filesystem cells."""
    import matplotlib.pyplot as plt
    import pandas as pd

    cells = {name: notebook(name, folder) for name in NOTEBOOKS}
    scope = dict(plt=plt, pd=pd, np=np, nx=nx, numbers=numbers)
    for name, (filename, index, expected) in FUNCTIONS.items():
        text = cells[filename][index]
        node, = [
            n for n in ast.parse(text).body
            if isinstance(n, ast.FunctionDef) and n.name == name
        ]
        source = ast.get_source_segment(text, node)
        if node.decorator_list or sha256(source.encode("utf-8")).hexdigest() != expected:
            raise ValueError(f"Unexpected upstream function {name}")
        exec(compile(source, f"{filename}#{name}", "exec"), scope)
    return SimpleNamespace(**{name: scope[name] for name in FUNCTIONS})
