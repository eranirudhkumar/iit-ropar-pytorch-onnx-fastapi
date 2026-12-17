# Fashion-MNIST ONNX API

This project serves a clothing classifier. You send one photo. The API resizes it to a 28 x 28 grayscale image, runs a saved ONNX model, and returns one of ten class names.

The model is already exported. This branch does not train a model.

## What you will run

Two programs talk to each other:

1. The API, a FastAPI service on port 8000.
2. The app, a Streamlit page. In Docker it is published on port 8502. On your machine, Streamlit uses port 8501.

```text
You
  |
  | open the page, or send an HTTP request
  v
Streamlit app                         optional, the page in the browser
  |
  | POST /predict with the image file
  v
FastAPI  (app/main.py)
  |
  | read the file, reject anything over 5 MB
  v
ONNXModel.predict  (app/inference.py)
  |
  | grayscale, 28 x 28, pixels divided by 255
  v
ONNX Runtime
  |
  | one forward pass on CPU
  v
artifacts/fashion_classifier.onnx
  |
  | 10 scores, one per class
  v
class name from artifacts/fashion_classifier_contract.json
  |
  v
JSON back to you: {"prediction": 5, "message": "Sandal"}
```

## The ten classes

The number in `prediction` is the position in this list. The text in `message` is the name at that position.

| Number | Name |
| --- | --- |
| 0 | T-shirt/top |
| 1 | Trouser |
| 2 | Pullover |
| 3 | Dress |
| 4 | Coat |
| 5 | Sandal |
| 6 | Shirt |
| 7 | Sneaker |
| 8 | Bag |
| 9 | Ankle boot |

A photo of a shoe can still be labeled Sandal, Sneaker, or Ankle boot. The model picks the highest score. It does not explain why.

## What the model expects

`artifacts/fashion_classifier_contract.json` is the written agreement between the file and the server.

- Input name: `images`
- Input shape: `[1, 1, 28, 28]`
- Layout: NCHW, which means batch, channels, height, width
- One channel, because the photo is grayscale
- Pixel values from 0.0 to 1.0
- Output name: `logits`
- Output shape: `[1, 10]`, ten raw scores in the class order above

The ONNX file is `artifacts/fashion_classifier.onnx`. Both files must sit in `artifacts/`. If either file is missing, the API refuses to start.

## Folder map

```text
app/main.py                  HTTP routes
app/inference.py             image prep and ONNX Runtime
app/schemas.py               the JSON response shape
frontend/streamlit_app.py    the page
frontend/api_client.py       the page's HTTP calls
frontend/components/         the upload form and the result panel
artifacts/                   the ONNX file and the class contract
tests/                       API and model checks
Dockerfile                   API image
Dockerfile.frontend          Streamlit image
compose.yaml                 runs both images together
pyproject.toml               Python packages
```

Some Python files start with a large commented block. Python ignores every line that starts with `#`. Those blocks are older examples. The running code is the part below them.

## Before you start

- Python 3.12
- [uv](https://docs.astral.sh/uv/) for installs and commands
- The two files in `artifacts/`

Open a terminal in this folder. Every command below assumes that folder is the current directory.

## 1. Install the API

```bash
uv sync
```

`uv sync` reads `pyproject.toml` and `uv.lock`, then creates `.venv` and installs the API packages:

- `fastapi` builds the HTTP service
- `uvicorn` runs it
- `onnxruntime` runs the ONNX file
- `pillow` reads the photo
- `numpy` holds the pixel grid
- `pydantic` checks the JSON response
- `python-multipart` lets FastAPI read an uploaded file

## 2. Start the API

```bash
uv run uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Read that command from left to right:

- `uv run` uses the project virtual environment
- `uvicorn` is the server
- `app.main:app` means the object named `app` inside `app/main.py`
- `--host 127.0.0.1` accepts connections from this computer only
- `--port 8000` is the port

Leave this terminal open. The log line `ONNX model loaded successfully` means startup worked. `Application startup complete` means the server is listening.

Open http://127.0.0.1:8000/docs for the interactive API page.

## 3. Check that the model is loaded

In a second terminal, from the same folder:

```bash
curl http://127.0.0.1:8000/health/live
```

```json
{"status": "alive"}
```

`alive` only means the process answered. It does not mean the model loaded.

```bash
curl http://127.0.0.1:8000/health/ready
```

```json
{"status": "ready", "model": "loaded"}
```

`ready` means `ONNXModel()` finished during startup. `GET /health` is the same check. It is hidden from the docs page.

If the model failed to load, this returns HTTP 503:

```json
{"detail": "Model is not ready"}
```

## 4. Classify one image

Use any PNG or JPEG. The server resizes it, so the original size does not have to be 28 x 28.

```bash
curl -F "file=@/path/to/photo.png" http://127.0.0.1:8000/predict
```

`-F` sends `multipart/form-data`. The field name must be `file`, because the route argument is `file: UploadFile`.

A successful body looks like this:

```json
{"prediction": 9, "message": "Ankle boot"}
```

- `prediction` is an integer from 0 to 9
- `message` is the class name for that integer

The same call in Python:

```python
import requests

with open("photo.png", "rb") as image_file:
    response = requests.post(
        "http://127.0.0.1:8000/predict",
        files={"file": ("photo.png", image_file, "image/png")},
        timeout=15,
    )

response.raise_for_status()
print(response.json())
```

## 5. Errors from /predict

| HTTP status | When it happens | Body |
| --- | --- | --- |
| 400 | The bytes are not a readable image | `{"detail": "Could not read that file as an image."}` |
| 413 | The file is larger than 5 MB | `{"detail": "Image is larger than 5 MB."}` |
| 422 | The request has no `file` field | FastAPI validation error |
| 503 | The model is not on `app.state` | `{"detail": "Model is not ready"}` |
| 500 | Inference failed for another reason | `{"detail": "Internal prediction error"}` |

A 500 does not include the Python traceback. The traceback is written to the API log.

## 6. Start the page

Install the page packages once. `--extra frontend` adds `streamlit` and `requests`. `--group dev` adds `pytest`, which you need for the tests later.

```bash
uv sync --extra frontend --group dev
```

The page's default API address is `http://127.0.0.1:8002`. The command in step 2 listens on port 8000, so set the address when you start the page:

```bash
API_BASE_URL=http://127.0.0.1:8000 uv run streamlit run frontend/streamlit_app.py
```

Open the URL Streamlit prints, usually http://127.0.0.1:8501.

On the page:

1. Use **Check API Health** in the sidebar. A ready API shows `Backend status: ready`.
2. Upload a clothing photo.
3. Press **Generate Prediction**.
4. The panel shows the class name and the class number.

If you press **Generate Prediction** with no file, the page shows `Upload a clothing image first.` and does not call the API.

## 7. Run the tests

With the dev packages installed:

```bash
uv run pytest
```

`tests/test_api.py` calls the routes with a stand-in model, so those tests do not need the ONNX file. `tests/test_inference.py` loads `artifacts/fashion_classifier.onnx` and runs one real prediction.

## 8. Run both with Docker

```bash
docker compose up --build
```

What Compose does:

- Builds the API from `Dockerfile` and names the container `pytorch-onnx-backend`.
- The API listens on port 8000 inside the Docker network. That port is not published on your computer.
- Builds the page from `Dockerfile.frontend`.
- Publishes the page as http://127.0.0.1:8502.
- Sets `API_BASE_URL` to `http://backend:8000`, which is the API container name.
- Waits until `GET /health/ready` succeeds before starting the page.

Stop it with Ctrl+C, or:

```bash
docker compose down
```

## How startup works

`app/main.py` creates one FastAPI object named `app`. Uvicorn imports that object and runs it.

```python
@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = None
    try:
        app.state.model = ONNXModel()
        yield
    finally:
        app.state.model = None
```

Line by line:

1. `app.state.model = None` marks the model as unavailable.
2. `ONNXModel()` opens the ONNX file, reads the contract, and builds one ONNX Runtime session.
3. `yield` is the pause. Requests are served only after this line.
4. When the process stops, the `finally` block drops the reference.

The model is loaded once. Each request reuses `app.state.model`.

`ONNXModel()` does this before it returns:

1. Resolve `artifacts/fashion_classifier.onnx`. You can pass another path to the constructor. The contract file must be in the same folder and must be named `fashion_classifier_contract.json`.
2. Stop if the ONNX file or the contract file is missing.
3. Read `class_names`. Stop if the list does not have ten names.
4. Create the session with `CPUExecutionProvider`.
5. Read the input name from the session. Stop if it is not the contract's `input_name` (`images`).

## How one prediction works

`POST /predict` in `app/main.py` is a normal function, so FastAPI runs it in a worker thread. The ONNX call does not sit on the event loop.

```python
def predict(http_request: Request, file: UploadFile = File(...)):
    model = getattr(http_request.app.state, "model", None)
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not ready")

    image_bytes = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(image_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image is larger than 5 MB.")

    prediction = model.predict(image_bytes)
    predicted_class = prediction[0]
    return {
        "prediction": predicted_class,
        "message": model.class_names[predicted_class],
    }
```

Line by line:

1. `File(...)` means the form field `file` is required. A missing field is HTTP 422.
2. Read `app.state.model`. If it is missing, return 503.
3. `MAX_UPLOAD_BYTES` is `5 * 1024 * 1024`, which is 5 MB.
4. `read(MAX_UPLOAD_BYTES + 1)` stops after 5 MB plus one byte. A larger file is not fully stored.
5. More than 5 MB returns 413.
6. `model.predict` returns a one-item list, such as `[9]`.
7. `prediction[0]` is the class number.
8. `class_names[predicted_class]` is the label, such as `Ankle boot`.
9. `PredictionResponse` in `app/schemas.py` requires `prediction` to be an `int` and `message` to be a `str`. FastAPI builds the JSON from that object.

Inside `ONNXModel.predict`:

```python
with Image.open(io.BytesIO(image_bytes)) as image:
    grayscale = image.convert("L").resize(
        (28, 28),
        Image.Resampling.BILINEAR,
    )
    pixels = np.array(grayscale, dtype=np.float32, copy=True)

pixels /= 255.0
input_array = np.ascontiguousarray(pixels.reshape(1, 1, 28, 28))
outputs = self.session.run(None, {self.input_name: input_array})
logits = outputs[0]
predictions = np.argmax(logits, axis=1)
return predictions.tolist()
```

Line by line:

1. `BytesIO` lets Pillow read the upload as if it were a file.
2. `convert("L")` makes one grayscale channel.
3. `resize((28, 28))` matches the model, using bilinear resampling.
4. `np.array(..., copy=True)` copies the pixels into a `float32` grid before Pillow closes the image.
5. `pixels /= 255.0` moves values from 0..255 into 0.0..1.0. That is the same scale as `ToTensor()` in the contract.
6. `reshape(1, 1, 28, 28)` adds the batch size and the channel. The result is NCHW.
7. `ascontiguousarray` gives ONNX Runtime one packed block of memory.
8. `session.run` executes the graph. The input dict key is `images`.
9. `outputs[0]` is the logit matrix, shape `[1, 10]`.
10. `argmax` picks the column with the highest score. That column number is the class.
11. `tolist()` turns the NumPy result into a plain Python list.

If Pillow cannot read the bytes, `predict` raises `ValueError`. The route catches that and returns HTTP 400. A logit matrix that is not `[1, 10]` raises `RuntimeError`, and the route returns HTTP 500.

## How the page calls the API

`frontend/streamlit_app.py` reads the API address once:

```python
API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8002")
```

If the variable is unset, the page calls port 8002. Set `API_BASE_URL` when your API is on another port.

After you submit a file, the page calls `predict` in `frontend/api_client.py`:

```python
requests.request(
    method="POST",
    url=f"{base_url.rstrip('/')}/predict",
    files={"file": (filename, image, "application/octet-stream")},
    timeout=15,
)
```

The client then checks that `prediction` is an integer and `message` is a string. `frontend/components/result_view.py` prints `message` as the class name and `prediction` as the class number.

Health uses a separate call:

```text
GET {API_BASE_URL}/health/ready
```

The client accepts the body only when `status` is `ready`.

## Packages by role

| Piece | Packages |
| --- | --- |
| API | fastapi, uvicorn, onnxruntime, pillow, numpy, pydantic, python-multipart |
| Page | streamlit, requests, plus the API packages |
| Tests | pytest, pytest-cov, httpx |

The API image installs the API row only (`uv sync --frozen --no-dev`). The page image adds the `frontend` extra.
