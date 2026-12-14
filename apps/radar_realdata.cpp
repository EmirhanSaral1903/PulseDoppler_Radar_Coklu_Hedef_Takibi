// Gercek veri dogrulamasi icin giris noktasi.
//
// Mod 1 (--adc): TI mmWave (or. IWR6843 + DCA1000) FMCW ham ADC kubu.
//   Giris: complex64 .npy, sekil (rx, chirp, ornek) veya (chirp, ornek).
//   Isleme: menzil FFT (Hann) -> Doppler FFT (Hamming) -> RX'ler uzerinde evre-dusuk
//   (non-coherent) toplam -> 2B CA-CFAR -> tespitler.
//   Not: FMCW'de alici "dechirp" yaptigi icin uyumlu filtre yerine menzil FFT'si kullanilir;
//   CFAR, tespit cikarimi ve takip modulleri ayni kalir.
//
// Mod 2 (--rd): Hazir menzil-Doppler guc haritasi (float32/float64 .npy, sekil (doppler, menzil)),
//   or. CARRADA veri setinin RD matrisleri. Yalnizca CFAR + tepe cikarimi uygulanir.
#include "radar/cfar.hpp"
#include "radar/fft.hpp"
#include "radar/npy.hpp"
#include "radar/waveform.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

using namespace radar;
namespace fs = std::filesystem;

namespace {

struct FmcwParams {
  double fc = 60.25e9;      // IWR6843: 60-64 GHz
  double slope = 60e12;     // [Hz/s] (60 MHz/us)
  double fs = 10e6;         // ADC ornekleme [Hz]
  double chirp_period = 100e-6;  // idle + ramp [s] (TDM-MIMO ise tum TX'lerin toplami)
};

FMatRM normalizeByNoise(const FMatRM& pw) {
  // Gurultu tabanini medyan ile kestir (ustel dagilimda medyan = ln2 * ortalama)
  std::vector<float> v(pw.data(), pw.data() + pw.size());
  std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
  const float noise = v[v.size() / 2] / std::log(2.0f);
  return pw / noise;
}

void writeDetections(const fs::path& path, const FMatRM& pw, const CfarResult& cr, double range_bin,
                     double vel_bin) {
  std::ofstream f(path);
  f << "dbin,rbin,range_m,velocity_mps,snr_db\n";
  const int Nd = static_cast<int>(pw.rows()), Nr = static_cast<int>(pw.cols());
  int n = 0;
  for (int d = 0; d < Nd; ++d)
    for (int r = 1; r < Nr - 1; ++r) {
      if (!cr.mask(d, r)) continue;
      bool mx = true;
      for (int dd = -1; dd <= 1 && mx; ++dd)
        for (int dr = -1; dr <= 1; ++dr)
          if ((dd || dr) && pw((d + dd + Nd) % Nd, r + dr) > pw(d, r)) { mx = false; break; }
      if (!mx) continue;
      ++n;
      f << d << ',' << r << ',' << r * range_bin << ',' << (d - Nd / 2) * vel_bin << ',' << lin2db(pw(d, r)) << '\n';
      std::printf("  tespit: menzil %.2f m, hiz %+.2f m/s, SNR %.1f dB\n", r * range_bin, (d - Nd / 2) * vel_bin,
                  lin2db(pw(d, r)));
    }
  std::printf("Toplam %d tepe (CFAR hucresi: %d)\n", n, cr.num_detections);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::printf("Kullanim:\n  radar_realdata --adc kup.npy CIKTI_DIZINI [fc slope fs Tc]\n"
                "  radar_realdata --rd rd_harita.npy CIKTI_DIZINI\n");
    return 1;
  }
  const std::string mode = argv[1], in = argv[2];
  const fs::path out = argc > 3 ? argv[3] : "outputs/realdata";
  fs::create_directories(out);
  try {
    const auto arr = npy::load(in);
    CfarConfig cc;
    cc.pfa = 1e-5;
    cc.guard_range = 2; cc.train_range = 8; cc.guard_doppler = 1; cc.train_doppler = 2;
    cc.notch_bins = -1;  // MTI yok: duran hedefler de tespit edilebilmeli

    if (mode == "--rd") {
      if (arr.shape.size() != 2) throw std::runtime_error("RD harita 2 boyutlu olmali");
      const int Nd = static_cast<int>(arr.shape[0]), Nr = static_cast<int>(arr.shape[1]);
      FMatRM pw(Nd, Nr);
      for (int i = 0; i < Nd * Nr; ++i)
        pw.data()[i] = arr.descr == "<f4" ? reinterpret_cast<const float*>(arr.bytes.data())[i]
                                          : static_cast<float>(reinterpret_cast<const double*>(arr.bytes.data())[i]);
      // CARRADA RD matrisleri dB olabilir: negatif/kucuk degerler yoksa ve aralik dar ise lineerlestir
      if (pw.maxCoeff() < 200.0f && pw.minCoeff() > -50.0f && (pw.maxCoeff() - pw.minCoeff()) < 150.0f &&
          pw.maxCoeff() > 30.0f)
        pw = pw.unaryExpr([](float v) { return std::pow(10.0f, v / 10.0f); });
      pw = normalizeByNoise(pw);
      const auto cr = runCfar(pw, cc);
      npy::saveMatrix((out / "rd_power.npy").string(), pw);
      npy::saveMatrix((out / "cfar_thr.npy").string(), cr.threshold);
      writeDetections(out / "detections.csv", pw, cr, 1.0, 1.0);
      std::printf("(Not: --rd modunda menzil/hiz birimleri hucre indeksidir)\n");
      return 0;
    }

    if (mode != "--adc") throw std::runtime_error("Bilinmeyen mod: " + mode);
    if (arr.descr != "<c8") throw std::runtime_error("ADC kubu complex64 olmali");
    FmcwParams fp;
    if (argc > 7) {
      fp.fc = std::stod(argv[4]); fp.slope = std::stod(argv[5]); fp.fs = std::stod(argv[6]);
      fp.chirp_period = std::stod(argv[7]);
    }
    int nrx = 1, nch, ns;
    if (arr.shape.size() == 3) { nrx = (int)arr.shape[0]; nch = (int)arr.shape[1]; ns = (int)arr.shape[2]; }
    else if (arr.shape.size() == 2) { nch = (int)arr.shape[0]; ns = (int)arr.shape[1]; }
    else throw std::runtime_error("ADC kubu (rx, chirp, ornek) veya (chirp, ornek) olmali");
    const cf* data = reinterpret_cast<const cf*>(arr.bytes.data());

    const int Nr = static_cast<int>(nextPow2(ns)), Nd = static_cast<int>(nextPow2(nch));
    const FFTPlan pr(Nr), pd(Nd);
    const auto wr = makeWindow("hann", ns), wd = makeWindow("hamming", nch);
    FMatRM pw = FMatRM::Zero(Nd, Nr / 2);  // kompleks taban bant ADC: pozitif vurus frekanslari
    std::vector<cf> buf;
    for (int rx = 0; rx < nrx; ++rx) {
      CMatRM rfft(nch, Nr);
      buf.assign(Nr, cf(0, 0));
      for (int c = 0; c < nch; ++c) {
        std::fill(buf.begin(), buf.end(), cf(0, 0));
        const cf* row = data + (static_cast<std::size_t>(rx) * nch + c) * ns;
        // Chirp basina DC (statik sizinti) kaldirma ve pencere
        cf mean(0, 0);
        for (int s = 0; s < ns; ++s) mean += row[s];
        mean /= static_cast<float>(ns);
        for (int s = 0; s < ns; ++s) buf[s] = (row[s] - mean) * wr[s];
        pr.forward(buf.data());
        for (int k = 0; k < Nr; ++k) rfft(c, k) = buf[k];
      }
      buf.assign(Nd, cf(0, 0));
      for (int k = 0; k < Nr / 2; ++k) {
        std::fill(buf.begin(), buf.end(), cf(0, 0));
        for (int c = 0; c < nch; ++c) buf[c] = rfft(c, k) * wd[c];
        pd.forward(buf.data());
        fftshift(buf.data(), Nd);
        for (int d = 0; d < Nd; ++d) pw(d, k) += std::norm(buf[d]);
      }
    }
    pw = normalizeByNoise(pw);
    const double range_bin = kC * fp.fs / (2.0 * fp.slope * Nr);
    const double lambda = kC / fp.fc;
    const double vel_bin = lambda / (2.0 * Nd * fp.chirp_period);
    std::printf("FMCW: %d RX, %d chirp, %d ornek -> RD %d x %d, menzil hucresi %.3f m, hiz hucresi %.3f m/s\n", nrx,
                nch, ns, Nd, Nr / 2, range_bin, vel_bin);
    const auto cr = runCfar(pw, cc);
    npy::saveMatrix((out / "rd_power.npy").string(), pw);
    npy::saveMatrix((out / "cfar_thr.npy").string(), cr.threshold);
    std::ofstream meta(out / "meta.csv");
    meta << "key,value\nrange_bin," << range_bin << "\nvel_bin," << vel_bin << '\n';
    writeDetections(out / "detections.csv", pw, cr, range_bin, vel_bin);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "Hata: %s\n", e.what());
    return 1;
  }
  return 0;
}
