# Ma’lumotlar to‘plamlari

Amaliy daftarlarda ishlatiladigan to‘plamlar kutubxonalar orqali bir qatorda yuklanadi, shuning uchun ularni alohida yuklab olish shart emas.

| To‘plam | Masala | Hajmi | Qanday yuklanadi |
|---|---|---|---|
| Iris | 3 sinfli klassifikatsiya | 150 × 4 | `sklearn.datasets.load_iris()` |
| Wine | 3 sinfli klassifikatsiya | 178 × 13 | `sklearn.datasets.load_wine()` |
| California Housing (uy narxlari) | Regressiya | 20 640 × 8 | `sklearn.datasets.fetch_california_housing()` |
| Titanic | Ikkilik klassifikatsiya | 891 × 12 | [Kaggle: Titanic](https://www.kaggle.com/c/titanic/data) yoki `seaborn.load_dataset("titanic")` |
| MNIST | Qo‘lda yozilgan raqamlar (10 sinf) | 70 000 tasvir, 28×28 | `keras.datasets.mnist.load_data()` |
| Fashion-MNIST | Kiyim turlari (10 sinf) | 70 000 tasvir, 28×28 | `keras.datasets.fashion_mnist.load_data()` |

Bu papkadagi [uy_narxlari_kichik.csv](uy_narxlari_kichik.csv) – 2-ma’ruza va 2-amaliy mashg‘ulotdagi o‘quv misoli uchun shartli (sun’iy) ma’lumotlar.
