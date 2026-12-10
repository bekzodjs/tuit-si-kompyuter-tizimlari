# Fan sillabusi

**Fan:** Sun’iy intellektga asoslangan kompyuter tizimlari muhandisligi
**Kafedra:** Kompyuter tizimlari
**O‘quv yili:** 2026/2027, I semestr
**Tuzuvchi:** Toxtamuratov Bekzod (AIB001 guruh magistranti), ilmiy rahbar Abdusalomov Akmalbek

## 1. Fanning maqsadi

Talabalarda sun’iy intellekt va mashinali o‘qitishning nazariy asoslari, neyron tarmoqlari va chuqur o‘qitish modellari, shuningdek ushbu modellarni ishga tushiradigan zamonaviy kompyuter tizimlari (GPU, tezlashtirgichlar, taqsimlangan va bulutli infratuzilma) haqida yaxlit bilim hamda ularni loyihalash va baholash ko‘nikmalarini shakllantirish.

## 2. Fanning vazifalari

- SI, mashinali o‘qitish va chuqur o‘qitishning asosiy tushunchalari va algoritmlarini o‘rgatish;
- Python, scikit-learn va TensorFlow/Keras yordamida model qurish, o‘qitish va baholashni o‘rgatish;
- SI vazifalari uchun apparat platformalar va hisoblash infratuzilmasini tanlash hamda ularning unumdorligini baholashni o‘rgatish;
- SI tizimlarini ishlab chiqarishga joriy etish (MLOps), xavfsizlik va etik masalalar bilan tanishtirish.

## 3. O‘quv natijalari

Fanni o‘zlashtirgan talaba:

- SI tizimlarining turlari va qo‘llanilish sohalarini tushuntira oladi;
- berilgan masala uchun mos mashinali o‘qitish usulini tanlab, modelni o‘qitadi va metrikalar bilan baholaydi;
- neyron tarmoq va CNN arxitekturalarini qurib, ularning parametrlarini hisoblay oladi;
- SI ishchi yuklamasi uchun hisoblash platformasini asoslab tanlaydi va unumdorligini tahlil qiladi;
- modelni joriy etish va monitoring qilish bosqichlarini rejalashtira oladi.

## 4. Soatlar taqsimoti

| Mashg‘ulot turi | Soat |
|---|---|
| Ma’ruza | 32 |
| Amaliy mashg‘ulot | 32 |
| Mustaqil ta’lim | 56 |
| **Jami** | **120** |

## 5. Ma’ruza mavzulari

| № | Mavzu | Soat |
|---|---|---|
| 1 | Sun’iy intellekt tushunchasi, rivojlanish tarixi va asosiy yo‘nalishlari | 2 |
| 2 | Mashinali o‘qitish asoslari: nazoratli, nazoratsiz va mustahkamlovchi o‘qitish | 2 |
| 3 | Regressiya va klassifikatsiya algoritmlari. Modelni baholash | 2 |
| 4 | Sun’iy neyron tarmoqlari. Perseptron va ko‘p qatlamli perseptron | 2 |
| 5 | Chuqur o‘qitish. Konvolyutsion neyron tarmoqlari (CNN) | 2 |
| 6 | Rekurrent tarmoqlar va Transformer arxitekturasi | 2 |
| 7 | SI uchun apparat platformalar: CPU, GPU, TPU, NPU, FPGA | 2 |
| 8 | GPU arxitekturasi va SI hisoblashlarini tezlashtirish | 2 |
| 9 | Taqsimlangan o‘qitish: ma’lumot va model parallelizmi | 2 |
| 10 | Chekka (edge) qurilmalarda SI: kvantlash va modelni siqish | 2 |
| 11 | SI tizimlari uchun bulutli infratuzilma va konteynerlash | 2 |
| 12 | Unumdorlikni tahlil qilish va baholash: profiling, benchmarking, Roofline modeli | 2 |
| 13 | Tizimlarning ishonchliligi va axborot xavfsizligi. SI tizimlari xavfsizligi | 2 |
| 14 | Katta til modellari uchun kompyuter tizimlari: LLM, RAG, vektor ma’lumotlar bazalari | 2 |
| 15 | Ekspluatatsiya texnologiyalari (MLOps): Model Registry, CI/CD, monitoring | 2 |
| 16 | SI tizimlarini loyihalashning amaliy holatlari. Yakuniy takrorlash | 2 |

## 6. Amaliy mashg‘ulotlar

| № | Mavzu | Resurs | Soat |
|---|---|---|---|
| 1–2 | Python, NumPy, pandas va Matplotlib bilan ishlash | [01_python_va_malumotlar.ipynb](../04-amaliy/01_python_va_malumotlar.ipynb) | 4 |
| 3–4 | Chiziqli regressiya: uy narxini bashorat qilish | [02_regressiya.ipynb](../04-amaliy/02_regressiya.ipynb) | 4 |
| 5–6 | Klassifikatsiya: Iris to‘plami, metrikalar | [03_klassifikatsiya_iris.ipynb](../04-amaliy/03_klassifikatsiya_iris.ipynb) | 4 |
| 7 | k-means klasterlash | [04_kmeans_klasterlash.ipynb](../04-amaliy/04_kmeans_klasterlash.ipynb) | 2 |
| 8–9 | Perseptronni NumPy’da noldan yozish | [05_perseptron_numpy.ipynb](../04-amaliy/05_perseptron_numpy.ipynb) | 4 |
| 10–11 | Keras’da MLP qurish va o‘qitish | [06_mlp_keras.ipynb](../04-amaliy/06_mlp_keras.ipynb) | 4 |
| 12–13 | CNN yordamida MNIST raqamlarini tanish | [07_cnn_mnist.ipynb](../04-amaliy/07_cnn_mnist.ipynb) | 4 |
| 14–16 | Mini-loyiha: tanlangan masala bo‘yicha model, unumdorlik tahlili va taqdimot | [Mustaqil ish](../06-mustaqil-ish/mustaqil-ish.md) | 6 |

## 7. Baholash

Baholash kafedra tomonidan tasdiqlangan tartibga muvofiq amalga oshiriladi. Taxminiy taqsimot:

| Nazorat turi | Ulush | Shakli |
|---|---|---|
| Joriy nazorat | 30% | Amaliy daftarlar, mustaqil ishlar |
| Oraliq nazorat | 20% | Test (test bankidan) |
| Yakuniy nazorat | 50% | Test va mini-loyiha himoyasi |

## 8. Asosiy adabiyotlar

To‘liq ro‘yxat: [08-adabiyotlar](../08-adabiyotlar/adabiyotlar.md).
