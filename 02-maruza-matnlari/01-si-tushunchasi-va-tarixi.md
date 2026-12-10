# 1-ma’ruza. Sun’iy intellekt tushunchasi, rivojlanish tarixi va asosiy yo‘nalishlari

**Reja:**

1. Sun’iy intellekt tushunchasi va ta’riflari
2. Tyuring testi va ratsional agent
3. Sun’iy intellektning rivojlanish tarixi
4. SI, mashinali o‘qitish va chuqur o‘qitish munosabati. SI turlari
5. Asosiy yo‘nalishlar va etik masalalar

**Tayanch iboralar:** sun’iy intellekt, ratsional agent, Tyuring testi, mashinali o‘qitish, chuqur o‘qitish, tor SI, umumiy SI.

---

## 1. Sun’iy intellekt tushunchasi va ta’riflari

Sun’iy intellekt (SI, ingl. *artificial intelligence*) – odatda inson aqlini talab qiladigan vazifalarni bajara oladigan kompyuter tizimlarini yaratish bilan shug‘ullanuvchi fan va texnologiyalar sohasi. Bunday vazifalarga idrok etish (ko‘rish, eshitish), o‘rganish, mulohaza yuritish, qaror qabul qilish va tabiiy tilni tushunish kiradi.

“Artificial intelligence” atamasi ilk bor 1956-yilda AQShning Dartmut kollejida o‘tkazilgan yozgi seminarda rasmiy qo‘llandi. Seminar tashkilotchilari – Jon Makkarti, Marvin Minski, Klod Shennon va Natanael Rochester – “o‘rganish yoki aqlning har qanday xususiyatini mashina modellashtira oladigan darajada aniq tavsiflash mumkin” degan farazdan kelib chiqqan edi. Shu sababli 1956-yil SI fanining tug‘ilgan yili hisoblanadi.

S. Rassel va P. Norvig o‘zlarining mashhur darsligida SI ga bo‘lgan yondashuvlarni ikki o‘lchov bo‘yicha guruhlaydi: tizim *fikrlashni* yoki *harakatni* modellashtiradimi va u *insonga o‘xshashlik* yoki *ratsionallik* (to‘g‘rilik) bilan baholanadimi. Natijada to‘rt yondashuv hosil bo‘ladi:

| | Insondek | Ratsional |
|---|---|---|
| **Fikrlash** | Kognitiv modellashtirish: inson tafakkurini takrorlash | Mantiq qonunlari: to‘g‘ri xulosa chiqarish qoidalari |
| **Harakat** | Tyuring testi: xatti-harakatni insonnikidan ajratib bo‘lmaydi | Ratsional agent: eng yaxshi kutilgan natijaga olib boruvchi harakat |

Zamonaviy SI asosan to‘rtinchi – **ratsional agent** yondashuviga tayanadi, chunki u aniq matematik ta’rifga ega va uni muhandislik nuqtai nazaridan baholash mumkin.

## 2. Tyuring testi va ratsional agent

**Tyuring testi.** 1950-yilda ingliz matematigi Alan Tyuring “Computing Machinery and Intelligence” maqolasida “Mashinalar fikrlay oladimi?” savoliga amaliy mezon taklif qildi. Testda hakam (C) parda ortidagi ikki suhbatdosh – inson (A) va mashina (B) bilan faqat matn orqali muloqot qiladi. Agar hakam qaysi biri mashina ekanini ishonchli aniqlay olmasa, mashina testdan o‘tgan, ya’ni “aqlli” hisoblanadi. Test SI ga qo‘yiladigan talablarni aniq ko‘rsatadi: tabiiy tilni qayta ishlash, bilimlarni saqlash, mulohaza yuritish va o‘rganish.

**Ratsional agent.** Agent – muhitni sensorlar orqali idrok etib, aktuatorlar orqali unga ta’sir ko‘rsatadigan har qanday tizim. Ratsional agent esa o‘zining idrok tarixi va bilimlaridan kelib chiqib, natija o‘lchovini eng katta qiladigan harakatni tanlaydi.

| Agent | Sensorlar | Aktuatorlar | Maqsad |
|---|---|---|---|
| Avtopilot | Kamera, lidar, GPS | Rul, tormoz, gaz | Xavfsiz yetib borish |
| Robot-changyutgich | Bamper, infraqizil datchik | G‘ildiraklar, cho‘tka | Toza pol |
| Chat-bot | Foydalanuvchi matni | Javob matni | To‘g‘ri va foydali javob |

Agentning harakati muhitni o‘zgartiradi, o‘zgargan muhit esa yangi idrokni yuzaga keltiradi – shu tarzda “idrok → qaror → harakat” sikli uzluksiz davom etadi.

## 3. Sun’iy intellektning rivojlanish tarixi

| Yil | Voqea |
|---|---|
| 1943 | U. Makkallok va U. Pits neyronning birinchi matematik modelini taklif qildi |
| 1950 | A. Tyuring testi |
| 1956 | Dartmut seminari – SI fanining boshlanishi |
| 1958 | F. Rozenblatt perseptroni – o‘rganuvchi birinchi neyron tarmoq |
| 1969 | M. Minski va S. Peypert bitta qatlamli perseptron XOR ni yecha olmasligini ko‘rsatdi |
| 1974–1980 | Birinchi “SI qishi”: kutilgan natijalar bo‘lmagani uchun moliyalashtirish qisqardi |
| 1980-yillar | Ekspert tizimlar davri; 1986-yilda backpropagation algoritmi ommalashdi |
| 1997 | IBM Deep Blue shaxmat bo‘yicha jahon chempioni G. Kasparovni yutdi |
| 2012 | AlexNet ImageNet tanlovida g‘olib bo‘ldi – chuqur o‘qitish davri boshlandi |
| 2016 | DeepMind AlphaGo Go o‘yinida Li Sedolni yutdi |
| 2022 | ChatGPT ommaga taqdim etildi – katta til modellari keng tarqaldi |
| 2024 | Fizika bo‘yicha Nobel mukofoti J. Xopfild va J. Xintonga neyron tarmoqlar sohasidagi ishlari uchun, kimyo bo‘yicha mukofotning bir qismi D. Xassabis va J. Jamperga oqsil tuzilishini bashorat qiluvchi SI uchun berildi |

Tarixdan ko‘rinadiki, SI to‘lqinsimon rivojlangan: katta umidlar davri pasayish (“qish”) bilan almashgan. Bugungi yuksalishning asosiy sabablari – katta hajmdagi ma’lumotlar, GPU kabi kuchli hisoblash qurilmalari va yangi algoritmlar.

## 4. SI, ML va DL munosabati. SI turlari

**Sun’iy intellekt** – eng keng tushuncha: aqlli xatti-harakatni modellashtiruvchi barcha usullar, jumladan qoidalarga asoslangan tizimlar. **Mashinali o‘qitish (ML)** – SI ning bir qismi: unda qoidalar dasturchi tomonidan yozilmaydi, model ularni ma’lumotlardan o‘zi o‘rganadi. **Chuqur o‘qitish (DL)** – ML ning bir qismi: ko‘p qatlamli neyron tarmoqlari belgilarni xom ma’lumotdan (piksellar, tovush, matn) avtomatik ajratadi. Demak, SI ⊃ ML ⊃ DL.

Imkoniyatlar darajasiga ko‘ra SI uch turga bo‘linadi:

| Turi | Ta’rif | Holati |
|---|---|---|
| Tor SI (ANI) | Bitta aniq vazifani yaxshi bajaradi: yuzni tanish, tarjima, tavsiya tizimlari | Bugun mavjud |
| Umumiy SI (AGI) | Inson darajasida turli vazifalarni o‘rgana oladi | Hali yaratilmagan |
| Super SI (ASI) | Barcha sohalarda insondan ustun | Gipotetik tushuncha |

Bugungi barcha amaliy tizimlar, jumladan katta til modellari ham, tor SI hisoblanadi.

## 5. Asosiy yo‘nalishlar va etik masalalar

SI ning asosiy yo‘nalishlari:

1. **Mashinali o‘qitish** – ma’lumotlardan qonuniyatlarni o‘rganish;
2. **Kompyuter ko‘rishi** – tasvir va videodagi obyektlarni tanish, segmentatsiya;
3. **Tabiiy tilni qayta ishlash** – matnni tushunish, tarjima, chat-botlar;
4. **Nutqni tanish va sintez qilish** – ovozli yordamchilar, avtomatik subtitrlar;
5. **Robototexnika** – muhitda mustaqil harakatlanish va manipulyatsiya;
6. **Ekspert tizimlar** – bilimlar bazasi asosida maslahat va qaror berish.

SI keng tarqalgani sari uning **etik masalalari** dolzarb bo‘lib bormoqda:

- **Maxfiylik** – shaxsiy ma’lumotlar model o‘qitishda ruxsatsiz ishlatilmasligi kerak;
- **Bias (noxolislik)** – o‘qitish ma’lumotlaridagi noxolislik kamsituvchi qarorlarga olib kelishi mumkin;
- **Javobgarlik** – SI xato qilganda ishlab chiquvchi, egasi va foydalanuvchining mas’uliyati aniq belgilanishi lozim.

Ishonchli SI shaffof, xolis, xavfsiz va inson nazoratida bo‘lishi kerak.

## Xulosa

Sun’iy intellekt – aqlli xatti-harakatni modellashtiruvchi kompyuter tizimlari haqidagi fan. Zamonaviy yondashuv ratsional agent tushunchasiga asoslanadi. SI 1956-yildan buyon to‘lqinsimon rivojlanib, bugun ma’lumotlar, hisoblash quvvati va algoritmlar tufayli yangi bosqichga chiqdi. Mashinali va chuqur o‘qitish SI ning eng tez rivojlanayotgan qismlari bo‘lib, keyingi ma’ruzalarda batafsil ko‘rib chiqiladi.

## Nazorat savollari

1. Sun’iy intellektga ta’rif bering.
2. Rassel–Norvigning to‘rt yondashuvini taqqoslang.
3. Tyuring testining mohiyati nimada?
4. Ratsional agent qanday tuzilgan? Misol keltiring.
5. SI, ML va DL qanday bog‘langan?
6. Tor, umumiy va super SI ning farqlarini ayting.

## Adabiyotlar

1. Russell S., Norvig P. *Artificial Intelligence: A Modern Approach.* 4th ed. – Pearson, 2021. – 1–2-boblar.
2. Goodfellow I., Bengio Y., Courville A. *Deep Learning.* – MIT Press, 2016. – 1-bob.
3. Mitchell T. M. *Machine Learning.* – McGraw-Hill, 1997. – 1-bob.
