# Pulse-Doppler Radar Sinyal İşleme Zinciri ve Çok Hedef Takibi

[English](README.md) | **Türkçe**

### Hava savunma radarı: LFM → uyumlu filtre → MTI → menzil-Doppler → CFAR → monopuls → EKF/IMM × GNN/JPDA

Uçtan uca bir kısa menzilli hava savunma (SHORAD) arama radarı zinciri. Ham ekodan başlayıp
doğrulanmış hedef izlerine kadar her halka **C++17 + Eigen** ile sıfırdan yazıldı; FFT dahil
harici DSP kütüphanesi kullanılmıyor. Görselleştirme Python (NumPy + Matplotlib) ile yapılıyor.

| Modül | İçerik |
|---|---|
| `fft` | Plan tabanlı iteratif radix-2 FFT, aşama başına bitişik twiddle dizileri |
| `waveform` | LFM darbe, rect/Hann/Hamming/Blackman/**Taylor** pencereleri, frekans bölgesinde uyumlu filtre |
| `scene` | Analitik CV/CT hedef kinematiği, radar denklemi, Swerling-1 RKA, yer ve yağmur kargaşası, **frekans bölgesinde kesirli gecikmeli** ham eko, Σ/Δ (monopuls) kanalları, eşzamanlı DBF huzmeleri |
| `processing` | Darbe sıkıştırma, MTI (2/3 darbeli iptal edici veya DC izdüşümü), döşemeli köşe dönüşü, Doppler filtre bankası |
| `cfar` | CA (1B/2B, integral görüntü), OS, GO-CFAR; sıfır-Doppler çentiği; tepe bulma, log-parabol interpolasyon, monopuls açı, CRLB benzeri ölçüm varyansı, yan lob bastırma, huzmeler arası birleştirme |
| `tracking` | Kutupsal + Doppler ölçümlü **EKF**, CV + CT± modelli **IMM**, **GNN** (Macar algoritması), **JPDA** (kümeleme + tam hipotez sayımı), IMM-PDA, M/N doğrulama, Doppler kör bölgesi farkındalığı, OSPA/RMSE/kimlik değişimi metrikleri |
| `apps/radar_sim` | Uçtan uca senaryo + 4 izleyici karşılaştırması + Monte Carlo |
| `apps/radar_bench` | Aşama bazlı performans ölçümü ve gerçek zamanlı bütçe |
| `apps/radar_realdata` | TI mmWave (IWR6843 + DCA1000) FMCW ham verisi ve CARRADA RD matrisleri için giriş noktası |
| `tests` | 88 kontrol: FFT, PSLR, Pfa, MTI, Macar, χ², OSPA, NEES, IMM, kesişen hedefler, NPY |

## Örnek sonuçlar

Tüm görseller `outputs/figures/` altında ve depodaki komutlarla yeniden üretilebilir. Veri
simülasyon kaynaklı; gerçek veri durumu en altta.

| | |
|---|---|
| ![PPI](outputs/figures/ppi_tracks.png) | ![IMM](outputs/figures/imm_model_probabilities.png) |
| **Takip (PPI).** Manevralı T1'i EKF+GNN her dönüşte kaybedip yeni kimlik açıyor; IMM+JPDA iki dönüş boyunca tek izle takip ediyor. | **IMM model olasılıkları.** −6°/s ve +6°/s dönüşlerde ilgili CT modeli ~1 saniyede devreye giriyor. |
| ![RD](outputs/figures/range_doppler_cfar.png) | ![MC](outputs/figures/tracking_summary_mc.png) |
| **Menzil-Doppler + CFAR.** MTI öncesi 70 dB'lik yer kargaşası sırtı, MTI sonrası artık ve CA-CFAR eşiği. | **10 Monte Carlo koşusu.** IMM kimlik değişimini ~5'ten ~1'e, hız hatasını ~9'dan ~4.5 m/s'ye indiriyor. |

Diğer grafikler: `waveform_pulse_compression.png` (PSLR), `mti_velocity_response.png`,
`pulse_compression_profile.png`, `ospa.png`, `benchmark.png`.

---

## Kurulum ve çalıştırma

**Gereksinimler:** C++17 derleyicisi (g++ 9+ / MSVC 2019+ / clang), CMake ≥ 3.16, Eigen 3.3+,
OpenMP (isteğe bağlı), Python 3.10+ (numpy, matplotlib).

Windows'ta MSYS2 UCRT64 ile test edildi (g++ 14.2, Eigen 3.4):

```powershell
C:\msys64\usr\bin\pacman -S --needed mingw-w64-ucrt-x86_64-eigen3
```

```powershell
py -3 -m pip install cmake ninja numpy matplotlib
```

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++
```

```powershell
cmake --build build
```

```powershell
build/radar_tests
```

```powershell
build/radar_sim --frames 60 --out outputs/run
```

```powershell
build/radar_sim --frames 60 --mc 10 --out outputs/mc
```

```powershell
build/radar_bench outputs 100
```

```powershell
py -3 python/visualize.py
```

`radar_sim` seçenekleri: `--cfar ca|os|go`, `--mti none|2pulse|3pulse|dc`, `--pfa 1e-6`,
`--seed`, `--snapshot <tarama>`.

> **Not:** Kütüphane `-march=native` ile derleniyor (`RADAR_NATIVE=ON`). Kütüphaneye kendi
> kodunu bağlayacaksan aynı bayrakla derle; aksi halde Eigen hizalama ABI'si uyuşmaz ve program
> çöker. Taşınabilir ikili için `-DRADAR_NATIVE=OFF` kullan.

---

## 1. Radar ve senaryo

| Parametre | Değer | Türetilen |
|---|---|---|
| Taşıyıcı | 3 GHz (S-bant) | λ = 0.10 m |
| LFM | B = 8 MHz, Tp = 20 µs | TB = 160, menzil çözünürlüğü 18.7 m |
| Örnekleme | 10 MHz kompleks, PRI başına 1000 örnek | menzil hücresi 15 m, enstrümante 12.0 km |
| PRF / CPI | 10 kHz, 64 darbe | CPI 6.4 ms, hız hücresi 7.8 m/s, belirsiz hız ±250 m/s, belirsiz menzil 15 km |
| Anten | 5° huzme, 12 eşzamanlı DBF alıcı huzmesi | sektör ±30°, Σ/Δ monopuls |
| Verici | 200 W tepe, G = 30 dB, F = 3 dB, L = 8 dB | |

**SNR bütçesi (1 m², 10 km):** tek darbe −7.0 dB + sıkıştırma 22.1 dB (Taylor kaybı dahil) +
Doppler entegrasyonu 16.7 dB (Hamming kaybı dahil) = **31.8 dB**.

**Senaryo (60 s, tarama periyodu 1 s):**

| Hedef | RKA | Özellik |
|---|---|---|
| T1 savaş uçağı | 3 m² | 180 m/s, t = 20–35 s arası −6°/s, t = 40–55 s arası +6°/s koordineli dönüş (~3.4 g) |
| T2 / T3 | 5 m² | t = 30 s'de aynı noktada kesişiyor; radyal hız farkı ~20 m/s |
| T4 küçük İHA | 0.05 m² | 25 m/s |
| T5 hızlı yaklaşan | 0.5 m² | −175 m/s radyal |
| T6 nakliye | 20 m² | 90 m/s, büyük ölçüde teğet uçuş |
| T7 | 2 m² | t = 15 s'de sahneye giriyor (iz başlatma testi) |

**Kargaşa:**
- Yer kargaşası 0.3–9 km arasında, 1 km'de 50 dB CNR, R⁻³ ile düşüyor, σv = 0.25 m/s.
  1 km altında STC (kazanç sınırlama) var.
- Yağmur 6–8 km ve −15°…0° arasında, ortalama hızı +12 m/s, σv = 2 m/s.
- Yavaş zaman modeli: her menzil hücresi, Doppler'i Gauss dağılımından çekilen 16 sinüzoidin
  toplamı. Üstüne −65 dB osilatör kararsızlık tabanı ekleniyor.

## 2. Sinyal işleme zinciri

```
ham Σ, Δ (64 × 1000)  →  uyumlu filtre (FFT 2048, Taylor)  →  MTI  →  köşe dönüşü + Hamming + Doppler FFT
  →  |Σ|²  →  CFAR (CA, menzil boyunca, Pfa 1e-6, ±1 hücre sıfır-Doppler çentiği)
  →  yerel tepe + log-parabol interpolasyon  →  monopuls az = θb + θ3·Re(Δ/Σ)/km
  →  yan lob bastırma  →  huzmeler arası birleştirme  →  ölçüm z = [r, az, ṙ], R (SNR'den)
```

Her aşama gürültü gücünü 1'de tutacak şekilde normalize ediliyor (uyumlu filtrede ‖h‖ = 1,
MTI ve Doppler penceresinde Σw² = 1). Böylece RD haritasındaki her hücrenin değeri doğrudan
SNR oluyor ve CFAR eşiği teoriyle birebir karşılaştırılabiliyor.

**Doğrulanmış sayılar (`radar_tests`):**

| Kontrol | Sonuç | Teori |
|---|---|---|
| Uyumlu filtre kazancı (rect) | 23.01 dB | 10·log10(200) = 23.01 dB |
| PSLR rect / Taylor (8× aşırı örnekleme) | −13.36 / −33.9 dB | −13.26 / ≈ −35 dB |
| Uçtan uca tek hedef RMS hatası | menzil 0.59 m, hız 0.10 m/s, azimut 0.018° | |
| CA (menzil), OS, CA (2B) ampirik Pfa | 1.00e-3, 1.02e-3, 0.97e-3 | 1e-3 |
| EKF NEES (50 koşu × 35 adım) | 3.8–4.1 | 4 |
| Ölçüm varyansı kalibrasyonu E[e²/σ²] (r, az, ṙ) | 0.22, 0.93, 0.62 | ≤ 1 (muhafazakâr) |

### MTI seçimi: yüksek PRF'de neden binom iptal edici değil?

PRF 10 kHz'de 3 darbeli iptal edicinin −3 dB noktası ~114 m/s'ye denk geliyor. Yani hava
hedeflerinin önemli kısmını da bastırıyor (30 m/s'de −8.4 dB; ideal kazanç ise +16.7 dB).
Varsayılan MTI bu yüzden **yavaş zamanda ortalama çıkarma** (0. derece polinom alt uzayına dik
izdüşüm). Çentiği ~1 Doppler hücresi genişliğinde (`mti_velocity_response.png`). Klasik
iptal ediciler `--mti 2pulse|3pulse` ile seçilebilir.

### CFAR'da karşılaşılan iki sorun

İlk sürümde tarama başına **~80 yanlış tespit** çıkıyordu (beklenen ~1). İki ayrı sebep vardı:

1. **2B CA-CFAR ve dar kargaşa sırtı.** MTI artığı sıfır-Doppler etrafında yalnızca ±1 hücre
   genişliğinde. Doppler yönündeki eğitim hücreleri temiz satırlardan geldiği için sırtta eşik
   düşük kalıyordu. Çözüm: menzil boyunca 1B CFAR ve ±1 hücrelik sıfır-Doppler çentiği.
2. **Kargaşa modeli.** AR(1) yavaş zaman süreci Lorentz spektrumu veriyor, bu da −50 dB'lik
   beyaz bir spektral taban demek. 300 m'de 66 dB'lik kargaşada bu taban tüm Doppler
   hücrelerine taşıyordu. Çözüm: Gauss spektrumlu sinüzoid toplamı, açıkça modellenmiş −65 dB
   osilatör tabanı ve STC.

Sonuçta yanlış tespit sayısı tarama başına **5.4**'e indi (10 MC). Kalanların büyük kısmı yağmur
kenarları ve yüksek SNR'li hedeflerin yan lobları; izleyici bunları yanlış ize dönüştürmüyor
(tarama başına 0.12–0.18 yanlış iz).

### Doppler kör bölgesi

Teğet uçan hedefler (|ṙ| < ~12 m/s) MTI çentiğine düşüp görünmez oluyor. T3 ilk 13 saniye bu
bölgede; T2 ve T6 da senaryonun bir kısmında. Bu fiziksel bir sınır ve Pd = 0.87'nin ana
sebebi. İzleyici, öngörülen |ṙ| kör hızın altındaysa tespit gelmemesini "kayıp" saymıyor
(en fazla 12 tarama). Böylece iz, kör bölgeden çıkan hedefi aynı kimlikle yeniden yakalıyor.

## 3. Takip

- **Durum:** [x, vx, y, vy]. **Ölçüm:** [r, az, ṙ], yani EKF Doppler'i de kullanıyor. Kesişen
  hedeflerde ilişkilendirmeyi asıl ayıran bilgi bu.
- **Tek noktadan iz başlatma:** konum kutupsaldan dönüştürülüyor. Hızın radyal bileşeni
  ṙ'den geliyor; teğet bileşen 250 m/s sigma ile bilinmeyen kabul ediliyor.
- **IMM:** CV (q = 0.5) ile CT(±5°/s, q = 1) modelleri, geçiş matrisi köşegeni 0.9. Gerçek
  dönüş hızı 6°/s; modeller kasıtlı olarak tam eşleşmiyor.
- **GNN:** (n_iz + n_ölçüm)² boyutlu genişletilmiş Macar matrisi. Atama maliyeti
  d² + ln|S|, kayıp maliyeti γ + ln|S|.
- **JPDA:** kapıları kesişen izler birleşim-bul ile kümeleniyor ve her kümedeki tüm olurlu
  ortak olaylar sayılıyor. IMM ile birlikte kullanıldığında model olabilirlikleri
  IMM-PDA formundan hesaplanıyor.
- **İz yönetimi:** 3/4 doğrulama, geçici izde 2, doğrulanmış izde 3 kayıpta silme, yinelenen
  izleri birleştirme.

**10 Monte Carlo koşusu (60 tarama):**

| İzleyici | OSPA [m] | Konum RMSE [m] | Hız RMSE [m/s] | Kapsama | Yanlış iz/tarama | Kimlik değişimi | Adım [µs] |
|---|---|---|---|---|---|---|---|
| EKF+GNN | 56.4 | 12.4 | 8.85 | 0.897 | 0.12 | 5.1 | 245 |
| EKF+JPDA | 54.6 | 12.5 | 9.13 | 0.902 | 0.12 | 5.2 | 201 |
| IMM+GNN | 46.3 | 13.3 | **4.39** | 0.921 | 0.18 | 1.0 | 285 |
| IMM+JPDA | **45.8** | 13.2 | 4.92 | **0.922** | 0.18 | **0.8** | 235 |

**Yorum:**
- IMM'in konum RMSE'si EKF'den biraz yüksek görünüyor. Bu bir **seçilim etkisi**: RMSE yalnızca
  eşleşen (≤ 150 m) iz-hedef çiftleri üzerinden hesaplanıyor. EKF manevra sırasında T1'i
  kaybettiği için en zor anlar onun ortalamasına hiç girmiyor. Bu yüzden OSPA, kapsama ve
  kimlik değişimi birlikte okunmalı. IMM bunların üçünde de açıkça önde.
- Bu senaryoda JPDA ile GNN arasındaki fark küçük. Kesişen hedefleri Doppler ölçümü zaten
  ayırıyor. JPDA'nın üstünlüğü, kapıları sık örtüşen yoğun kargaşada belirginleşir.

## 4. Gerçek zamanlı bütçe ve performans

`radar_bench` her aşamayı 100 tekrarla ölçüyor (ortalama, medyan, p95), ardından CPI'ı huzmeleri
iş parçacıklarına dağıtarak işliyor. Ölçüm makinesi: 20 mantıksal çekirdek, g++ 14.2 `-O3
-march=native`.

> **Ölçüm koşulu uyarısı:** Ölçümler sırasında CPU kısıtlı çalışıyordu. Benchmark'ın başında
> alınan referans ölçümünde (1e8 bağımlı toplama) **1.2 s** çıktı; tipik bir masaüstü çekirdekte
> bu 0.1–0.3 s sürer. Mutlak süreler bu yüzden muhtemelen 4–5 kat kötümser, oranlar ise geçerli.
> `outputs/benchmark.csv` her koşuda bu referansı da yazıyor.

| Aşama (tek huzme, tek kanal, 1 iş parçacığı) | Süre |
|---|---|
| Darbe sıkıştırma (64 × FFT/IFFT 2048) | ~5.9–6.4 ms |
| Köşe dönüşü + Doppler FFT | ~1.9 ms |
| CA-CFAR (integral görüntü) | ~2.0 ms |
| OS-CFAR (nth_element) | ~56 ms |
| MTI, \|x\|², tespit çıkarımı | < 0.5 ms |

**Bütçe:**

- **Sürekli akış:** 12 huzme × 2 kanalı her CPI'da (6.4 ms) işlemek **62.8 GFLOP/s** gerektiriyor;
  giriş veri hızı 240 MS/s kompleks (1.9 GB/s). Huzme-paralel CPU uygulaması 7.8 GFLOP/s'ye
  ulaşıyor: CPI başına 51 ms, yani bütçenin %800'ü. Bu donanımda gerçek zamanda ~1.5 huzme
  işlenebiliyor.
- **Arama zamanlaması:** Tarama periyodu (1 s) başına tek CPI işleniyorsa doluluk **%5**. Bu
  kullanım için sistem rahatça gerçek zamanlı.
- **Takip:** 20 hedefe kadar adım başına < 1 ms. 100 hedefte GNN ~24 ms, JPDA ~5 ms. GNN'in
  genişletilmiş Macar matrisi O((n_iz + n_ölçüm)³) büyüyor; JPDA ise küçük bağımsız kümelere
  ayrışıyor. Büyük ölçekte GNN için kapı tabanlı kümeleme ya da seyrek auction algoritması
  gerekir.

**Akış bütçesini kapatmak için yapılacaklar (etki sırasıyla):**
1. FFT: kendi radix-2 FFT'si yerine FFTW/MKL/pocketfft gibi SIMD'li radix-4/8 bir kütüphane.
   Beklenen kazanç 4–8×; darbe sıkıştırma toplam sürenin ~%60'ı.
2. Gerçek veri yolunda darbe sıkıştırmayı FPGA'ya (ya da GPU'da cuFFT ile toplu işlemeye) taşımak.
   Gerçek radarlarda da bu aşama genellikle FPGA'da çalışır.
3. Ayrık (split) re/im bellek düzeni ve tüm aşamaları tek bir döşemeli geçişte birleştirmek.
4. OS-CFAR için sıralı kayan pencere (O(log n) güncelleme).

Bu çalışmada yapılan iyileştirmeler: aşama başına bitişik twiddle dizileri (FFT 52 → 38 µs),
huzme-paralel işleme (CPI 228 → 51 ms), döşemeli köşe dönüşü, satır-öncelikli integral görüntü
ve 0. derece MTI için doğrudan ortalama çıkarma. Eko simülatörü de huzme başına bağımsız RNG
akışıyla paralelleştirildi; sonuç iş parçacığı sayısından bağımsız ve tekrarlanabilir.
60 taramalık tam koşu 63 s'den 13 s'ye indi.

## 5. Gerçek veri doğrulaması (ileri seviye)

Ayrıntılar [docs/gercek_veri.md](docs/gercek_veri.md) içinde. Özet:

- **TI IWR6843ISK** ~243 USD, ancak ham ADC verisi için **DCA1000EVM** (~750–865 USD) şart.
  Toplam ≈ 1 100 USD; DCA1000 bulunabilirliği sınırlı (12 haftalık teslim süresi).
- Kod hazır: `python/realdata.py ti2npy` (DCA1000 LVDS → küp) ve `radar_realdata --adc`
  (menzil FFT → Doppler FFT → CFAR). **Sentetik DCA1000 kaydıyla gidiş-dönüş testi geçiyor**
  (3/3 hedef bir hücre içinde).
- **CARRADA** RD matrisleri için `--rd` modu hazır, ancak gerçek bir CARRADA dosyasıyla
  denenmedi. Bu adım için veri setinin indirilmesi gerekiyor.

## Sınırlamalar

- 2B geometri (yükseklik yok). Gerçek bir hava savunma radarında 3B ve yükseklik ölçümü gerekir.
- Darbe tutulması (eclipsing), menzil ve hız belirsizliğinin çözümü (çoklu PRF) ve ikinci tur
  ekolar modellenmedi. Tüm hedefler belirsizlik sınırları içinde.
- Monopuls oranı doğrusal bölge varsayımıyla üretiliyor. Huzmeler eşzamanlı (DBF) kabul edildi.
- Ölçüm varyansları CRLB benzeri formüllerle hesaplanıyor; kalibrasyon ≤ 1, yani hafif muhafazakâr.
- GO-CFAR eşik çarpanı yaklaşık (yarım pencere CA çarpanı).
- Benchmark sayıları kısıtlı bir CPU durumunda alındı (bkz. bölüm 4).

## Dizin yapısı

```
include/radar/        başlıklar (common, params, fft, waveform, scene, processing, cfar, npy)
include/radar/tracking/  models, imm, hungarian, tracker, metrics
src/                  uygulamalar
apps/                 radar_sim, radar_bench, radar_realdata
tests/test_main.cpp   88 kontrol
python/               visualize.py, realdata.py
docs/gercek_veri.md   TI kartı maliyeti, veri setleri, doğrulama planı
outputs/              CSV/NPY çıktılar ve figures/
```

## Lisans

Kod [MIT](LICENSE) lisansıyla dağıtılır. Üçüncü taraf veri setleri ve kütüphaneler kendi lisanslarına tabidir.
