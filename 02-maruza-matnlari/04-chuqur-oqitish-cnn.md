# 4-ma’ruza. Chuqur o‘qitish. Konvolyutsion neyron tarmoqlari (CNN)

**Reja:**

1. Chuqur o‘qitish tushunchasi va uning omillari
2. Nega tasvirlar uchun oddiy MLP yaramaydi
3. Konvolyutsiya va pooling amallari
4. CNN arxitekturasi va regulyarizatsiya
5. Mashhur modellar va qo‘llanilish sohalari

**Tayanch iboralar:** chuqur o‘qitish, konvolyutsiya, filtr, belgilar xaritasi, padding, stride, pooling, dropout, augmentatsiya.

---

## 1. Chuqur o‘qitish tushunchasi va uning omillari

Chuqur o‘qitish – ko‘p qatlamli neyron tarmoqlari yordamida ma’lumotlarning **ierarxik belgilarini** avtomatik o‘rganish. Tasvirni tanishda birinchi qatlamlar qirralar va rang o‘zgarishlarini, o‘rta qatlamlar shakl va obyekt qismlarini, oxirgi qatlamlar esa butun obyektni (“mushuk”) aniqlaydi. Klassik ML dan farqli ravishda belgilarni qo‘lda ajratish shart emas.

2012-yildan boshlangan yuksalishning uchta omili bor:

- **Ma’lumot** – ImageNet kabi katta belgilangan to‘plamlar (14 milliondan ortiq tasvir);
- **GPU** – minglab parallel yadrolar matritsa amallarini tez bajaradi;
- **Algoritmlar** – ReLU, dropout, partiyali normallashtirish (BatchNorm), qoldiq bog‘lanishlar (ResNet).

## 2. Nega tasvirlar uchun oddiy MLP yaramaydi

224×224 o‘lchamli rangli tasvirda 224·224·3 = 150 528 ta kirish bor. Agar birinchi to‘liq bog‘langan qatlamda 1000 neyron bo‘lsa, faqat shu qatlamning o‘zida 150 528·1000 ≈ 150 million vazn hosil bo‘ladi. Bu xotira va hisoblash uchun juda qimmat, ustiga model osongina overfittingga uchraydi. Bundan tashqari, MLP piksellarning fazoviy joylashuvini hisobga olmaydi.

CNN ikki g‘oya orqali bu muammoni hal qiladi:

- **Lokal bog‘lanish** – har bir neyron tasvirning kichik sohasini (masalan 3×3) ko‘radi;
- **Vaznlarni bo‘lishish** – bitta filtr butun tasvir bo‘ylab yuradi, ya’ni bir xil vaznlar hamma joyda qayta ishlatiladi.

Masalan, 3 kanalli kirishga 64 ta 3×3 filtr qo‘llanilsa, parametrlar soni 3·3·3·64 + 64 = 1 792 ta, xolos.

## 3. Konvolyutsiya va pooling amallari

**Konvolyutsiya.** Filtr (yadro) tasvir ustiga qo‘yiladi, mos elementlar ko‘paytirilib yig‘iladi va natija chiqish xaritasining bitta katagiga yoziladi. So‘ng filtr S qadamga (stride) siljiydi va jarayon takrorlanadi. Natijada **belgilar xaritasi** hosil bo‘ladi. Turli filtrlar turli belgilarni – vertikal va gorizontal qirralar, burchaklar, teksturalarni – aniqlaydi; ularning qiymatlari o‘qitish jarayonida o‘rganiladi.

**Chiqish o‘lchami formulasi:**

O = (N − F + 2P) / S + 1

bu yerda N – kirish o‘lchami, F – filtr o‘lchami, P – chekkalarni to‘ldirish (padding), S – qadam.

| N | F | P | S | Hisob | O |
|---|---|---|---|---|---|
| 32 | 5 | 0 | 1 | (32 − 5 + 0)/1 + 1 | 28 |
| 224 | 3 | 1 | 1 | (224 − 3 + 2)/1 + 1 | 224 |
| 224 | 2 | 0 | 2 | (224 − 2 + 0)/2 + 1 | 112 |

**Pooling.** Max pooling har bir sohadan eng katta qiymatni oladi. 2×2 oyna va S = 2 bilan 4×4 xarita 2×2 ga kamayadi, ya’ni elementlar soni 4 marta qisqaradi. Pooling hisoblashni tezlashtiradi va tasvirdagi kichik siljishlarga chidamlilik beradi; uning o‘qitiladigan parametrlari yo‘q.

## 4. CNN arxitekturasi va regulyarizatsiya

Odatiy CNN ikki qismdan iborat:

1. **Belgilarni ajratuvchi qism:** [Konvolyutsiya + ReLU] → Pooling bloklari bir necha marta takrorlanadi. Chuqurlashgan sari xaritalar o‘lchami kichrayadi, kanallar (filtrlar) soni esa ortadi.
2. **Klassifikator:** Flatten (xaritalarni vektorga yoyish) → to‘liq bog‘langan qatlamlar → Softmax. Softmax har bir sinf uchun ehtimol beradi, ehtimollar yig‘indisi 1 ga teng.

**Regulyarizatsiya** – overfittingning oldini olish usullari:

- **Dropout** – o‘qitishda neyronlarning bir qismi (masalan 50%) tasodifan o‘chiriladi, tarmoq bitta neyronga tayanib qolmaydi;
- **Augmentatsiya** – tasvirlar aylantiriladi, qirqiladi, aks ettiriladi, yorqinligi o‘zgartiriladi, natijada o‘qitish to‘plami sun’iy ravishda ko‘payadi;
- **Early stopping** – validatsiya xatosi o‘sishni boshlaganda o‘qitish to‘xtatiladi va eng yaxshi vaznlar saqlanadi.

## 5. Mashhur modellar va qo‘llanilish sohalari

| Model | Yil | Parametrlar | Asosiy yangilik |
|---|---|---|---|
| LeNet-5 | 1998 | ≈ 60 ming | Qo‘lda yozilgan raqamlarni tanish |
| AlexNet | 2012 | ≈ 60 mln | ReLU, dropout, GPU’da o‘qitish; ImageNet g‘olibi |
| VGG-16 | 2014 | ≈ 138 mln | Faqat 3×3 filtrlardan iborat chuqur tarmoq |
| ResNet-50 | 2015 | ≈ 25,6 mln | Qoldiq (skip) bog‘lanishlar juda chuqur tarmoqlarni o‘qitish imkonini berdi |
| U-Net | 2015 | ≈ 31 mln | Kodlovchi–dekodlovchi tuzilma; har bir pikselni sinflash (semantik segmentatsiya) |

**Qo‘llanilishi:**

- **Tibbiyot** – rentgen, KT va MRT tasvirlarida o‘sma va kasallik belgilarini aniqlash;
- **Transport** – avtopilotda piyodalar, yo‘l belgilari va chiziqlarni real vaqtda tanish;
- **Qishloq xo‘jaligi va ekologiya** – sun’iy yo‘ldosh va dron tasvirlarida ekin holati, qurg‘oqchilik va yer degradatsiyasini kuzatish.

## Xulosa

CNN lokal bog‘lanish va vaznlarni bo‘lishish tufayli tasvirlar bilan MLP dan ancha samarali ishlaydi. Konvolyutsiya belgilarni ajratadi, pooling o‘lchamni kamaytiradi, to‘liq bog‘langan qatlamlar esa yakuniy qarorni chiqaradi. Zamonaviy kompyuter ko‘rishi tizimlari shu tamoyillarga asoslangan.

## Nazorat savollari

1. Chuqur o‘qitishning klassik ML dan farqi nima?
2. Nega tasvirlar uchun MLP samarasiz?
3. Konvolyutsiya amalini misolda tushuntiring.
4. N = 64, F = 3, P = 1, S = 2 bo‘lsa, O nechaga teng?
5. Max pooling qanday vazifani bajaradi?
6. ResNet va U-Net qaysi muammolarni hal qiladi?

## Adabiyotlar

1. Goodfellow I., Bengio Y., Courville A. *Deep Learning.* – MIT Press, 2016. – 9-bob.
2. Chollet F. *Deep Learning with Python.* 2nd ed. – Manning, 2021. – 8–9-boblar.
3. Géron A. *Hands-On Machine Learning…* 3rd ed. – O’Reilly, 2022. – 14-bob.
