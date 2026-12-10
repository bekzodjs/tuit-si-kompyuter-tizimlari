# 2-ma’ruza. Mashinali o‘qitish asoslari: nazoratli, nazoratsiz va mustahkamlovchi o‘qitish

**Reja:**

1. Mashinali o‘qitish ta’rifi
2. An’anaviy dasturlash va mashinali o‘qitish
3. Mashinali o‘qitish turlari
4. Regressiya, klassifikatsiya, klasterlash va mustahkamlovchi o‘qitish
5. ML loyihasining bosqichlari va modelni baholash

**Tayanch iboralar:** o‘qitish to‘plami, belgi, nishon, regressiya, klassifikatsiya, klasterlash, overfitting, metrika.

---

## 1. Mashinali o‘qitish ta’rifi

T. Mitchell (1997) bergan ta’rif eng ko‘p keltiriladi: *agar dasturning T vazifalardagi P o‘lchov bilan baholanadigan natijasi E tajriba ortishi bilan yaxshilansa, dastur E tajribadan o‘rganadi.*

Spam filtri misolida:

- **T (vazifa)** – kelgan xatni “spam” yoki “spam emas” deb ajratish;
- **P (o‘lchov)** – to‘g‘ri ajratilgan xatlar ulushi (aniqlik);
- **E (tajriba)** – foydalanuvchi belgilagan minglab xatlar to‘plami.

## 2. An’anaviy dasturlash va mashinali o‘qitish

An’anaviy dasturlashda dasturchi qoidalarni o‘zi yozadi: dasturga *ma’lumotlar va qoidalar* beriladi, u *javoblarni* chiqaradi. Mashinali o‘qitishda esa algoritmga *ma’lumotlar va to‘g‘ri javoblar* beriladi, u *qoidalarni* – modelni – o‘zi topadi. Keyin model yangi, ilgari ko‘rmagan ma’lumotlarga javob berish uchun ishlatiladi.

ML qoidalarni qo‘lda yozish juda qiyin bo‘lgan masalalarda (tasvirni tanish, nutq, spam) yoki qoidalar tez o‘zgaradigan holatlarda ayniqsa samarali.

## 3. Mashinali o‘qitish turlari

| Turi | Ma’lumot | Asosiy masalalar | Misollar |
|---|---|---|---|
| Nazoratli (supervised) | Belgilangan: har bir misolga to‘g‘ri javob berilgan | Regressiya, klassifikatsiya | Narxni bashorat qilish, spam filtri |
| Nazoratsiz (unsupervised) | Belgilanmagan | Klasterlash, o‘lchamni kamaytirish | Mijozlarni segmentlash, PCA |
| Mustahkamlovchi (reinforcement) | Muhit bilan o‘zaro ta’sir, mukofot | Strategiya (siyosat) topish | O‘yinlar, robotlarni boshqarish |

## 4. Asosiy masalalar

**Regressiya** – uzluksiz son qiymatni bashorat qilish. Masalan, uy maydoni (x) bo‘yicha uning narxini (y) bashorat qilish. Eng sodda model – chiziqli regressiya:

ŷ = w·x + b

Bu yerda w (og‘irlik) va b (siljish) shunday tanlanadiki, bashorat ŷ bilan haqiqiy qiymat y orasidagi o‘rtacha kvadratik xato eng kichik bo‘lsin.

**Klassifikatsiya** – obyektni oldindan belgilangan sinflardan biriga ajratish. *Ikkilik* klassifikatsiyada ikkita sinf bo‘ladi (spam / spam emas). Model odatda ehtimol chiqaradi, masalan “spam – 0,92”, va chegara (ko‘pincha 0,5) bo‘yicha sinf tanlanadi. *Ko‘p sinfli* klassifikatsiyada (mushuk / it / quyon, 0–9 raqamlar) har bir sinfga ehtimol beriladi va eng kattasi tanlanadi.

**Klasterlash** – belgilanmagan ma’lumotlarni o‘xshashligiga ko‘ra guruhlarga ajratish. Eng mashhur algoritm – **k-means**:

1. k ta markaz (sentroid) tasodifiy tanlanadi;
2. har bir nuqta eng yaqin markazga biriktiriladi;
3. har bir markaz o‘z klasteridagi nuqtalarning o‘rtachasiga ko‘chiriladi;
4. markazlar o‘zgarmay qolguncha 2–3-qadamlar takrorlanadi.

**Mustahkamlovchi o‘qitish** – agent muhit bilan sinov va xato orqali o‘zaro ta’sir qiladi: har bir t qadamda u harakat aₜ ni bajaradi, muhit esa yangi holat sₜ₊₁ va mukofot rₜ₊₁ ni qaytaradi. Agentning maqsadi – umumiy mukofotni maksimallashtiruvchi strategiyani topish. AlphaGo shu usul yordamida o‘qitilgan.

## 5. ML loyihasining bosqichlari va modelni baholash

Har qanday ML loyihasi quyidagi bosqichlardan o‘tadi:

1. Muammoni aniqlash va maqsadni o‘lchanadigan qilib belgilash;
2. Ma’lumot yig‘ish;
3. Ma’lumotlarni tozalash va tayyorlash (bo‘sh qiymatlar, kodlash, masshtablash);
4. Modelni tanlash va o‘qitish;
5. Baholash;
6. Joriy etish va monitoring.

Odatda ish vaqtining katta qismi ma’lumotlarni yig‘ish va tayyorlashga ketadi. Ma’lumotlar uchga bo‘linadi: **o‘qitish** (~70%), **validatsiya** (~15%, giperparametrlarni tanlash uchun) va **test** (~15%, yakuniy baholash uchun) to‘plamlari.

**Overfitting va underfitting.** Juda sodda model ma’lumotdagi qonuniyatni ham ushlay olmaydi (*underfitting*): o‘qitish va validatsiya xatolari ikkalasi ham katta. Juda murakkab model esa o‘qitish ma’lumotlarini “yodlab oladi” (*overfitting*): o‘qitish xatosi kichrayib boradi, validatsiya xatosi esa o‘sa boshlaydi. Optimal model – validatsiya xatosi eng kichik bo‘lgan nuqta.

**Baholash metrikalari:**

| Metrika | Formula | Masala |
|---|---|---|
| MSE | (1/n)·Σ(yᵢ − ŷᵢ)² | Regressiya; kichik bo‘lsa yaxshi |
| R² | 1 − Σ(yᵢ − ŷᵢ)² / Σ(yᵢ − ȳ)² | Regressiya; 1 ga yaqin bo‘lsa yaxshi |
| Accuracy | To‘g‘ri javoblar / barcha javoblar | Klassifikatsiya; sinflar muvozanatli bo‘lsa |
| Precision | TP / (TP + FP) | “Ijobiy” deganlarimizning qanchasi to‘g‘ri |
| Recall | TP / (TP + FN) | Haqiqiy ijobiylarning qanchasini topdik |
| F1 | 2·P·R / (P + R) | Sinflar nomutanosib bo‘lsa |

## Xulosa

Mashinali o‘qitish qoidalarni ma’lumotlardan avtomatik topadi. Masala turiga qarab nazoratli, nazoratsiz yoki mustahkamlovchi o‘qitish tanlanadi. Model sifati faqat u ko‘rmagan ma’lumotlarda, masalaga mos metrika bilan baholanadi.

## Nazorat savollari

1. Mitchell ta’rifidagi T, P va E ni o‘z misolingizda tushuntiring.
2. ML an’anaviy dasturlashdan nimasi bilan farq qiladi?
3. Nazoratli va nazoratsiz o‘qitish farqi nima?
4. k-means algoritmi qadamlarini ayting.
5. Overfitting nima va u qanday aniqlanadi?
6. Qachon accuracy o‘rniga F1 ishlatiladi?

## Adabiyotlar

1. Géron A. *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow.* 3rd ed. – O’Reilly, 2022. – 1–4, 9-boblar.
2. Mitchell T. M. *Machine Learning.* – McGraw-Hill, 1997. – 1-bob.
3. Bishop C. M. *Pattern Recognition and Machine Learning.* – Springer, 2006. – 1-bob.
