# Image Compression Using DCT and Adaptive Quantization

Python ile geliştirilen eğitim amaçlı, kayıplı görüntü sıkıştırma prototipi.
DCA1 özel bir ikili formattır; JPEG değildir.

## Kurulum
```bash
python -m pip install -r requirements.txt
python -m unittest -v
```

## Kullanım
```bash
python codec.py encode input.png output.dca --quality 50
python codec.py decode output.dca reconstructed.png
python codec.py compare input.png --quality 50
python codec.py encode input.png fixed.dca --quality 50 --fixed
```

## Algoritma
8×8 bloklara ayırma, kenar doldurma, -128 seviye kaydırma, ortonormal DCT-II
(C @ block @ C.T), kuantizasyon, zigzag sıralama ve sıfır koşuları ile ikili
kodlama. IDCT (C.T @ coefficients @ C) ile ters işlem yapılır.
Adaptif yöntem blok standart sapmasına göre s = clip(round(150-1.5*sigma),55,150)
ölçeği kullanır. Bu deneysel bir sezgisel yöntemdir; üstünlüğü henüz doğrulanmamıştır.
Sabit yöntemde s=100. Blok ölçekleri dosyada saklanır.

## Ölçümler
MSE, PSNR, gerçek kodlanmış bayt sayısı, ham piksel boyutuna göre sıkıştırma oranı,
piksel başına bit ve işlem süresi. DCA1 dosyası bazı görüntülerde ham veriden
büyük olabilir. Karşılaştırma için aynı fotoğraflarda çeşitli kalite seviyeleri
ve aynı bit/piksel düzeyinde PSNR değerlendirilmelidir.

## Durum ve sınırlamalar
İlk prototip; gri ve RGB destekler, RGB kanalları bağımsız işlenir.
Huffman, renk alt örnekleme ve SSIM henüz eklenmedi.
Birim testler matematiksel doğrulama içindir, deneysel veri değildir.
Deneyler için ekip üyelerinin kendi gerçek fotoğrafları kullanılmalıdır.
Yapay zekâ desteğiyle hazırlanan başlangıç sürümüdür; nihai deney sonuçları yoktur.
