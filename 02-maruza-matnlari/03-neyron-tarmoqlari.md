# 3-ma’ruza. Sun’iy neyron tarmoqlari. Perseptron va ko‘p qatlamli perseptron

**Reja:**

1. Biologik va sun’iy neyron
2. Perseptron va uni o‘qitish qoidasi
3. XOR muammosi va faollashtirish funksiyalari
4. Ko‘p qatlamli perseptron va forward pass
5. Backpropagation va optimizatorlar

**Tayanch iboralar:** neyron, vazn, siljish (bias), faollashtirish funksiyasi, perseptron, yashirin qatlam, gradiyent, backpropagation.

---

## 1. Biologik va sun’iy neyron

Inson miyasida taxminan 86 milliard neyron bor. Biologik neyron **dendritlar** orqali boshqa neyronlardan signal qabul qiladi, **soma** (hujayra tanasi) ularni yig‘adi, yig‘indi ma’lum chegaradan oshsa, neyron **akson** bo‘ylab impuls yuboradi, u **sinapslar** orqali keyingi neyronlarga uzatiladi.

Sun’iy neyron – shu mexanizmning soddalashtirilgan matematik modeli. U kirishlar x₁, …, xₙ ni vaznlar w₁, …, wₙ ga ko‘paytirib yig‘adi, siljish b ni qo‘shadi va natijani faollashtirish funksiyasi f dan o‘tkazadi:

z = Σ wᵢxᵢ + b,  ŷ = f(z)

**Misol.** x = (1; 0,5), w = (0,4; −0,2), b = 0,1 bo‘lsin. U holda z = 0,4·1 + (−0,2)·0,5 + 0,1 = 0,4. Agar f – sigmoida bo‘lsa, ŷ = 1 / (1 + e^(−0,4)) ≈ 0,60.

## 2. Perseptron va uni o‘qitish qoidasi

F. Rozenblatt perseptroni (1958) – zinapoyasimon faollashtirishli bitta neyron: z > 0 bo‘lsa ŷ = 1, aks holda ŷ = 0. U quyidagi qoida bilan o‘qitiladi:

wᵢ(yangi) = wᵢ + η·(y − ŷ)·xᵢ,  b(yangi) = b + η·(y − ŷ)

bu yerda η – o‘qitish tezligi, y – to‘g‘ri javob. Javob to‘g‘ri bo‘lsa (y = ŷ), vaznlar o‘zgarmaydi.

**AND funksiyasi misoli (η = 1).** Boshlang‘ich holat: w = (0; 0), b = 0. x = (1; 1), y = 1 kirishda z = 0, demak ŷ = 0 – xato (y − ŷ = 1). Yangilash: w = (1; 1), b = 1. Barcha misollar to‘g‘ri ajratilguncha jarayon takrorlanadi.

Agar sinflarni bitta to‘g‘ri chiziq (giper-tekislik) bilan ajratish mumkin bo‘lsa, perseptron qoidasi chekli qadamda yechimga yaqinlashishi isbotlangan.

## 3. XOR muammosi va faollashtirish funksiyalari

XOR funksiyasi (0,0)→0, (0,1)→1, (1,0)→1, (1,1)→0. Tekislikda 1-sinf nuqtalari diagonalda, 0-sinf nuqtalari esa boshqa diagonalda joylashgan, shuning uchun ularni **bitta to‘g‘ri chiziq bilan ajratib bo‘lmaydi**. M. Minski va S. Peypert 1969-yilda bitta qatlamli perseptronning bu cheklovini ko‘rsatdi. Yechim – yashirin qatlamli tarmoq.

Yashirin qatlam foyda berishi uchun faollashtirish funksiyasi **nochiziqli** bo‘lishi shart: aks holda bir nechta chiziqli qatlam bitta chiziqli qatlamga teng bo‘lib qoladi.

| Funksiya | Formula | Qiymatlar oralig‘i | Izoh |
|---|---|---|---|
| Sigmoida | 1 / (1 + e⁻ᶻ) | (0; 1) | Ehtimol chiqishi uchun qulay; katta |z| da gradiyent yo‘qoladi |
| Tanh | (eᶻ − e⁻ᶻ) / (eᶻ + e⁻ᶻ) | (−1; 1) | Nolga nisbatan simmetrik |
| ReLU | max(0, z) | [0; ∞) | Tez hisoblanadi; yashirin qatlamlarda eng ko‘p ishlatiladi |
| Leaky ReLU | max(0,1z; z) | (−∞; ∞) | Manfiy sohada ham kichik gradiyent beradi |

## 4. Ko‘p qatlamli perseptron va forward pass

Ko‘p qatlamli perseptron (MLP) kirish qatlami, bir yoki bir nechta yashirin qatlam va chiqish qatlamidan iborat. Har bir neyron oldingi qatlamning barcha neyronlariga ulangan (to‘liq bog‘langan qatlam).

**Forward pass** – signalning kirishdan chiqishga uzatilishi:

h = f(W₁x + b₁),  ŷ = g(W₂h + b₂)

Keyin xato funksiyasi L(y, ŷ) hisoblanadi: regressiyada odatda MSE, klassifikatsiyada kross-entropiya.

**Parametrlar soni.** n kirishli va m neyronli to‘liq bog‘langan qatlamda n·m vazn va m siljish bor. Masalan, 784 → 128 qatlamida 784·128 + 128 = 100 480 parametr.

## 5. Backpropagation va optimizatorlar

Tarmoqni o‘qitish – xato L ni kamaytiradigan vaznlarni topish. Buning uchun har bir vazn bo‘yicha gradiyent ∂L/∂w kerak. **Backpropagation** (xatoni teskari tarqatish) zanjir qoidasidan foydalanadi:

∂L/∂w = ∂L/∂ŷ · ∂ŷ/∂z · ∂z/∂w

Gradiyentlar chiqish qatlamidan kirish tomonga qatlamma-qatlam hisoblanadi, so‘ng vaznlar gradiyent tushish qoidasi bilan yangilanadi:

w ← w − η·∂L/∂w

Bu sikl har bir paket (batch) uchun takrorlanadi; barcha o‘qitish ma’lumotlaridan bir marta o‘tish **epoxa** deyiladi.

**Optimizatorlar:**

- **SGD** – w ← w − η·g. Eng sodda, lekin shovqinli va sekin yaqinlashadi.
- **Momentum** – v ← βv + g, w ← w − η·v. Oldingi qadamlar “inersiyasi” tebranishlarni kamaytiradi va tezlashtiradi.
- **Adam** – momentum g‘oyasini har bir vazn uchun moslashuvchan qadam bilan birlashtiradi. Amaliyotda eng ko‘p ishlatiladi; odatiy o‘qitish tezligi η ≈ 0,001.

## Xulosa

Sun’iy neyron – vaznli yig‘indi va nochiziqli funksiyadan iborat oddiy hisoblash birligi. Bitta neyron faqat chiziqli ajraladigan masalalarni yecha oladi; yashirin qatlamlar va nochiziqli faollashtirish bu cheklovni olib tashlaydi. Tarmoq backpropagation va gradiyent tushish orqali o‘qitiladi.

## Nazorat savollari

1. Sun’iy neyron qanday qismlardan iborat?
2. z = Σwx + b formulasini misolda tushuntiring.
3. Perseptron o‘qitish qoidasini yozing.
4. Nega bitta perseptron XOR ni yecha olmaydi?
5. ReLU sigmoidadan qanday afzal?
6. Backpropagationda zanjir qoidasining roli nima?

## Adabiyotlar

1. Goodfellow I., Bengio Y., Courville A. *Deep Learning.* – MIT Press, 2016. – 6, 8-boblar.
2. Géron A. *Hands-On Machine Learning…* 3rd ed. – O’Reilly, 2022. – 10–11-boblar.
3. Bishop C. M. *Pattern Recognition and Machine Learning.* – Springer, 2006. – 5-bob.
