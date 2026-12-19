# Sample images for Fashion-MNIST prediction

These are real Fashion-MNIST test images, one per class.
Upload any of them in the Streamlit page or with curl.

| File | Expected class |
| --- | --- |
| `00_T-shirt_top.png` | T-shirt/top |
| `01_Trouser.png` | Trouser |
| `02_Pullover.png` | Pullover |
| `03_Dress.png` | Dress |
| `04_Coat.png` | Coat |
| `05_Sandal.png` | Sandal |
| `06_Shirt.png` | Shirt |
| `07_Sneaker.png` | Sneaker |
| `08_Bag.png` | Bag |
| `09_Ankle_boot.png` | Ankle boot |

Example:

```bash
curl -F "file=@samples/08_Bag.png" http://127.0.0.1:8000/v1/predict
```
