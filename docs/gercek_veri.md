# Gerçek veri doğrulaması: TI IWR6843 ve açık veri setleri

Bu belge projenin "ileri seviye" ayağını anlatıyor: simülasyonda doğrulanan zinciri gerçek
radar verisiyle sınamak. Kod tarafı hazır ve sentetik bir gidiş-dönüş testiyle doğrulandı.
Gerçek kart ya da veri seti bu çalışmada **kullanılmadı**, o adım donanım veya indirme bekliyor.

## 1. Donanım seçeneği: TI IWR6843 + DCA1000EVM

| Kart | Ne işe yarar | Fiyat (Aralık 2026, distribütör) |
|---|---|---|
| IWR6843ISK | 60–64 GHz, 3 TX / 4 RX FMCW radar EVM'si | ~242.55 USD (DigiKey, stokta 30 adet) |
| IWR6843AOPEVM | Anten-paket-üstü sürüm, daha küçük | ~206.51 USD (DigiKey) |
| **DCA1000EVM** | **Ham ADC verisi için zorunlu.** LVDS akışını Ethernet ile PC'ye aktarır | 752–865 USD (Arrow 752 USD stokta yok, Mouser ~830 USD, DigiKey 864.81 USD) |

- Ham veri için toplam maliyet **≈ 1 070–1 110 USD**. Gümrük, KDV ve kargo ayrıca eklenir.
  Kartın kendisi ucuz, maliyeti asıl DCA1000 belirliyor.
- TI.com stok miktarını yalnızca giriş yapınca gösteriyor. DigiKey'de DCA1000 için tek adet stok
  ve 12 haftalık standart teslim süresi görünüyor, yani bulunabilirlik sınırlı.
- DCA1000 olmadan kart yalnızca işlenmiş nokta bulutu verir (UART, mmWave SDK demo). Bu veri
  CFAR/takip katmanını sınamaya yeter, ancak darbe sıkıştırma ve Doppler katmanlarını sınamaz.
- Yazılım tarafı ücretsiz: mmWave Studio (Windows) ile chirp yapılandırılır ve `.bin` kaydı alınır.
- Bütçe kısıtlıysa: önce açık veri setleriyle (aşağıda) zinciri doğrula, kartı sonra al.

> Fiyatlar distribütör sayfalarından ve Octopart karşılaştırmasından alındı; sık değişir.
> Sipariş öncesi güncel fiyatı kontrol et.

### Bu projedeki yol

```
mmWave Studio kaydı (adc_data.bin)
   └─ python/realdata.py ti2npy  → küp (rx, chirp, örnek) complex64 .npy
        └─ build/radar_realdata --adc küp.npy ÇIKTI fc slope fs Tc
             menzil FFT (Hann) → Doppler FFT (Hamming) → RX'ler üzerinde evre-duyarsız toplam
             → 2B CA-CFAR → tepe listesi (detections.csv) + RD haritası (rd_power.npy)
```

- FMCW'de alıcı sinyali "dechirp" eder. Bu yüzden uyumlu filtrenin yerini menzil FFT'si alır.
  CFAR, tespit çıkarımı ve takip modülleri aynı kalır.
- `ti2npy`, TI'ın xWR16xx/18xx/68xx kompleks 2-lane LVDS düzenini uygular. Bu düzende int16
  dizisinin her dörtlüsü `[I0, I1, Q0, Q1]` iki örnek verir ve her chirp'te RX blokları sırayla
  gelir (TI SWRA581, `readDCA1000.m`). TDM-MIMO kayıtlarında `--ntx/--tx` ile tek bir TX'in
  chirp'leri seçilir.
- Hız işareti: pozitif değer uzaklaşan hedef demek.

### Sentetik gidiş-dönüş testi (yapıldı)

Gerçek kayıt yokken format dönüştürücüsünü ve FMCW zincirini doğrulamak için bilinen üç hedefli
bir DCA1000 `.bin` dosyası üretiliyor:

```powershell
py -3 python/realdata.py synth-ti outputs/realdata/synth.bin
py -3 python/realdata.py ti2npy outputs/realdata/synth.bin outputs/realdata/cube.npy
build/radar_realdata --adc outputs/realdata/cube.npy outputs/realdata 60.25e9 60e12 10e6 100e-6
py -3 python/realdata.py check outputs/realdata
```

Sonuç: 3/3 hedef bir hücre içinde bulundu. Örneğin 3.20 m, +1.50 m/s için ölçülen 3.22 m,
+1.55 m/s; menzil hücresi 0.098 m, hız hücresi 0.389 m/s. Bu test **bit düzenini ve işaret
kurallarını kendi içinde** doğruluyor. Gerçek bir TI kaydıyla karşılaştırma yapılmadığı için
bayt sırası varsayımının gerçek kartta da tuttuğu ilk kayıtta kontrol edilmeli. Pratik bir
yol: köşe yansıtıcıyı bilinen bir mesafeye koyup menzili ölçmek.

## 2. Açık veri setleri

| Veri seti | İçerik | Bu projeye uygunluk |
|---|---|---|
| **CARRADA** (Valeo/Mines ParisTech, 2020) | 77 GHz FMCW, RAD tensörleri, RD ve RA matrisleri, kamera + yarı otomatik nesne etiketleri (yaya, bisikletli, araba) | **En kolay başlangıç.** RD matrisleri doğrudan `radar_realdata --rd` ile CFAR'a verilebilir. Etiketlerle Pd/Pfa ölçülebilir |
| **RADIal** (Valeo, 2022) | Yüksek çözünürlüklü 12 TX × 16 RX ham ADC verisi, kamera, lidar, GPS | Ham ADC olduğu için menzil/Doppler FFT katmanı da sınanır. Veri büyük (yüzlerce GB) ve MIMO kanal düzeni proje kodunu gerektiriyor |
| RADDet, CRUW | RAD tensörleri / RA haritaları | Alternatif |

CARRADA için:

```powershell
py -3 python/realdata.py carrada-rd <dizi>/range_doppler_numpy/000100.npy outputs/carrada/rd.npy
build/radar_realdata --rd outputs/carrada/rd.npy outputs/carrada
```

`--rd` modu dB ölçekli girişi algılayıp lineerleştiriyor, gürültü tabanını medyanla
normalize ediyor, CFAR ve tepe çıkarımı yapıyor. Menzil ve hız birimleri bu modda hücre
indeksi olarak kalıyor; CARRADA'nın menzil ve hız çözünürlüğü ile çarpılmalı.
**Bu mod gerçek bir CARRADA dosyasıyla henüz denenmedi.**

## 3. Önerilen doğrulama planı

1. CARRADA'dan birkaç dizi indir, RD karelerinde CFAR çalıştır, etiketli nesnelerle eşleştirip
   Pd ve kare başına yanlış alarm sayısını hesapla. Simülasyondaki Pfa teorisiyle karşılaştır.
2. Aynı dizide ardışık karelerin tespitlerini izleyiciye ver. Ölçüm vektörü burada
   (menzil, açı, hız) olur; açı RA matrisinden alınır. İz sürekliliğini etiketlerle ölç.
3. Kart alınırsa: köşe yansıtıcı ile menzil/hız kalibrasyonu yap, ardından yürüyen insan ve
   araba kayıtlarıyla IMM'nin manevra tepkisini gerçek veride gözle.

## Kaynaklar

- TI IWR6843ISK: https://www.ti.com/tool/IWR6843ISK
- TI DCA1000EVM: https://www.ti.com/tool/DCA1000EVM
- TI IWR6843AOPEVM: https://www.ti.com/tool/IWR6843AOPEVM
- DigiKey IWR6843ISK: https://www.digikey.com/en/products/detail/texas-instruments/IWR6843ISK/10434492
- DigiKey DCA1000EVM: https://www.digikey.com/en/products/detail/texas-instruments/DCA1000EVM/9860001
- DigiKey IWR6843AOPEVM: https://www.digikey.com/en/products/detail/texas-instruments/IWR6843AOPEVM/12165115
- Octopart DCA1000EVM karşılaştırması: https://octopart.com/part/texas-instruments/DCA1000EVM
- TI SWRA581, "Mmwave Radar Device ADC Raw Data Capture" (DCA1000 veri düzeni)
- Ouaknine vd., "CARRADA Dataset: Camera and Automotive Radar with Range-Angle-Doppler Annotations", ICPR 2020
- Rebut vd., "Raw High-Definition Radar for Multi-Task Learning" (RADIal), CVPR 2022
