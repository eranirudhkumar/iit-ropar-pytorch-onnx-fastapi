# Internet clothing photos for prediction

Random clothing photos from Unsplash. Each file is already saved here and can also be downloaded again with `curl`.

These are real photos, not Fashion-MNIST pixels. The model often misses the true class on internet photos. For labels that match the training data, use the files in `samples/` such as `08_Bag.png`.

| Local file | Closest class | Download again |
| --- | --- | --- |
| `tshirt.jpg` | T-shirt/top | [Unsplash](https://images.unsplash.com/photo-1521572163474-6864f9cf17ab?auto=format&fit=crop&w=640&q=80) |
| `trousers.jpg` | Trouser | [Unsplash](https://images.unsplash.com/photo-1473966968600-fa801b869a1a?auto=format&fit=crop&w=640&q=80) |
| `dress.jpg` | Dress | [Unsplash](https://images.unsplash.com/photo-1595777457583-95e059d581b8?auto=format&fit=crop&w=640&q=80) |
| `coat.jpg` | Coat | [Unsplash](https://images.unsplash.com/photo-1539533018447-63fcce2678e3?auto=format&fit=crop&w=640&q=80) |
| `sandal.jpg` | Sandal | [Unsplash](https://images.unsplash.com/photo-1603487742131-4160ec999306?auto=format&fit=crop&w=640&q=80) |
| `sneaker.jpg` | Sneaker | [Unsplash](https://images.unsplash.com/photo-1542291026-7eec264c27ff?auto=format&fit=crop&w=640&q=80) |
| `bag.jpg` | Bag | [Unsplash](https://images.unsplash.com/photo-1548036328-c9fa89d128fa?auto=format&fit=crop&w=640&q=80) |
| `ankle_boot.jpg` | Ankle boot | [Unsplash](https://images.unsplash.com/photo-1608256246200-53e635b5b65f?auto=format&fit=crop&w=640&q=80) |

## Use a local copy

```bash
curl -F "file=@samples/internet/sneaker.jpg" http://127.0.0.1:8000/v1/predict
```

## Download from the internet, then predict

```bash
curl -L -o sneaker.jpg "https://images.unsplash.com/photo-1542291026-7eec264c27ff?auto=format&fit=crop&w=640&q=80"
curl -F "file=@sneaker.jpg" http://127.0.0.1:8000/v1/predict
```

```bash
curl -L -o bag.jpg "https://images.unsplash.com/photo-1548036328-c9fa89d128fa?auto=format&fit=crop&w=640&q=80"
curl -F "file=@bag.jpg" http://127.0.0.1:8000/v1/predict
```

In the Streamlit page, upload any file from `samples/internet/`.
