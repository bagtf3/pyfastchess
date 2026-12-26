# pyfastchess

`pyfastchess` is a Python package that provides **fast chess move generation and board state utilities** via a C++ backend with [pybind11](https://github.com/pybind/pybind11).  

It is designed as a drop-in replacement for slower pure-Python libraries (like [`python-chess`](https://github.com/niklasf/python-chess)) when you need blazing-fast move generation or efficient tensor encodings for machine learning.

---

## 🚀 Features
- Uses [Disservin’s `chess-library`](https://github.com/Disservin/chess-library) (C++17) for high-performance board and move operations (vendored in `vendor/chess.hpp`).  
- Exposes a Pythonic API for:
  - Creating boards from FEN
  - Generating legal moves
  - Pushing/popping moves
  - Accessing piece locations and bitboards
  - Exporting tensor encodings (e.g. `encode("xc0-bpa")`, `lc0_features()`) for neural nets
- Built with [pybind11](https://github.com/pybind/pybind11) and [scikit-build-core](https://scikit-build-core.readthedocs.io).

---

## 📦 Installation

```bash
git clone https://github.com/yourname/pyfastchess.git
cd pyfastchess
pip install -e .
```

The search controller runs on ONNX Runtime's C++ API. The build expects the
official CPU release unpacked at `third_party/onnxruntime` (git-ignored):

```bash
mkdir -p third_party && cd third_party
curl -L -o ort.zip https://github.com/microsoft/onnxruntime/releases/download/v1.18.0/onnxruntime-win-x64-1.18.0.zip
unzip ort.zip && mv onnxruntime-win-x64-1.18.0 onnxruntime && rm ort.zip
```

`onnxruntime.dll` is installed next to `_core`, and `pyfastchess/__init__.py`
adds that directory to the DLL search path before importing `_core`.

---

## 🧑‍💻 Usage

```python
import pyfastchess as fc

# Start a new game
b = fc.Board()

print("FEN:", b.fen())
print("Legal moves:", b.legal_moves()[:10])

b.push_uci("e2e4")
b.push_uci("e7e5")

row = b.encode("xc0-bpa")
print(row.shape)      # (1349,) uint8
```

---

## 📜 License

- **pyfastchess bindings (this repo):** MIT License © 2025 bagtf3
- **chess-library (vendored):** MIT License © 2021–present Disservin. Vendored as `vendor/chess.hpp` from [github.com/Disservin/chess-library](https://github.com/Disservin/chess-library).  

---

## 🙏 Credits

- [Disservin’s chess-library](https://github.com/Disservin/chess-library) — high-performance C++ chess core that powers this package.  
- [pybind11](https://github.com/pybind/pybind11) — modern C++ ↔ Python bindings.  
- [scikit-build-core](https://scikit-build-core.readthedocs.io) — Python build system.  
