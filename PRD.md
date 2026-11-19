# PRD: Gerçek Zamanlı Multi-API Oyun Altyazı Çevirmeni

## 1. Proje Özeti ve Temel Mühendislik İlkeleri
- **Amaç:** Türkçe altyazı desteği olmayan PC oyunlarında, oyun dosyalarına veya belleğine (RAM/DLL) müdahale etmeden ekran üzerindeki altyazıları gerçek zamanlı okuyup birden fazla yapay zeka API'si arasından en yüksek kaliteli ve en düşük gecikmeli çeviriyi şeffaf bir katmanla ekrana yansıtmak.
- **Anti-Cheat Güvenliği:** Sistem tamamen harici ekran yakalama ve şeffaf pencere (overlay) mantığıyla çalışır; oyun sürecine enjeksiyon yapmaz.
- **Ekran Modu Gereksinimi:** Windows pencere yöneticisi gereği hedef oyunun **Borderless Windowed (Çerçevesiz Pencere)** modunda çalışması gerekir.
- **BYOK (Bring Your Own Key):** Kullanıcı kendi API anahtarlarını (Gemini, Claude, OpenAI, DeepL) veya yerel modelini (Ollama) yapılandırır.
- **Performans Bütçesi:** Yerel işleme (yakalama + ön işleme + OCR + sıfır maliyetli filtre + yerel hakem) toplamda **50 ms altında** kalmalı, arayüz ve oyun FPS'i etkilenmemelidir.
- **DPI Farkındalığı:** Uygulama, Windows ölçekleme (%125 / %150) kaynaklı koordinat kaymalarını önlemek için **Per-Monitor DPI Aware** olarak başlatılır.

---

## 2. Teknoloji Yığını (Tech Stack)

| Katman | Teknoloji / Kütüphane | Rolü |
|---|---|---|
| **Dil & Çalışma Zamanı** | Python 3.11+ (`asyncio`) | Asenkron boru hattı ve paralel API orkestrasyonu |
| **Ekran Yakalama** | `dxcam` (DirectX Desktop Duplication) | GPU üzerinden düşük maliyetli ROI yakalama |
| **Görüntü İşleme** | `opencv-python-headless`, `numpy` | Piksel farkı, renk/parlaklık maskeleme, 2x ölçekleme |
| **OCR Motorları** | `winrt` (Windows Native OCR) + `rapidocr-onnxruntime` | Varsayılan hızlı OCR + zorlu fontlar için hibrit alternatif |
| **Önbellek & Eşleştirme** | `sqlite3` (kalıcı) + RAM `dict` + `rapidfuzz` | Sıfır maliyetli şablon, maskeleme ve benzerlik araması |
| **Ağ & API İstemcisi** | `httpx` (`AsyncClient`) | Bağlantı havuzlu (connection pooling) paralel HTTP istekleri |
| **Overlay & Ayarlar UI** | `PySide6` (Qt6) + `qasync` + `pywin32` / `ctypes` | Click-through overlay, `F9` ROI seçici, ayarlar paneli |
| **Paketleme** | `Nuitka` veya `PyInstaller` | GitHub Releases için tek tıkla çalışan Windows `.exe` |

---

## 3. Bileşen Bazlı Teknik Spesifikasyon

### Modül 1: Ekran Yakalama ve Görüntü Ön İşleme (`core/capture.py`, `core/preprocess.py`)
- **ROI Yakalama:** Sadece kullanıcının seçtiği altyazı kutusu saniyede **10–15 kare** hızla yakalanır.
- **Değişiklik Algılama:** Yeni kare bir önceki kare ile piksel farkı / SSIM üzerinden kıyaslanır. Değişiklik eşik değerinin altındaysa işlem durur (CPU/GPU tüketimi sıfıra iner).
- **Ön İşleme Boru Hattı:**
  1. Gri tonlama veya kullanıcının seçtiği altyazı rengine (beyaz/sarı) göre parlaklık/renk maskeleme (arka plan gürültüsünü temizler).
  2. İnce font doğruluğu için görüntüyü **2x büyütme (upscaling)**.
  3. Satır başı ve sonundaki harflerin kesilmemesi için dört kenara **12 piksel boş çerçeve (padding)** ekleme.

### Modül 2: Hibrit OCR ve Metin Temizleyici (`core/ocr/`)
- **Arayüz:** Tüm motorlar ortak bir `BaseOCR` sınıfından (`extract_text(image) -> str`) türetilir.
- **Motorlar:** Varsayılan olarak sıfır kurulumlu **WinRT Native OCR** (15–30 ms); stilize RPG fontları için ayarlardan seçilebilen **RapidOCR (ONNX)**.
- **Sanitizer:** Çok satırlı altyazılardaki gereksiz satır kırılmalarını birleştirir, arka plan gürültüsünden oluşan tekil sembolleri (`|`, `_`, `~`) temizler.

### Modül 3: Daktilo Efekti Durum Makinesi (`core/debounce.py`)
- **Typing (Yazım) Durumu:** Yeni OCR metni önceki metnin uzantısıysa (harf harf akıyorsa) çeviri tetiklenmez, kararlılık sayacı sıfırlanır.
- **Stable (Kararlı) Durum:** Metin **150–250 ms** boyunca sabit kalırsa (veya tek harflik OCR titremesi hariç en az %95 benzerse) tamamlandı kabul edilir ve sonraki katmana iletilir.
- **Erken Cümle Kuralı:** Uzun monologlarda metin akmaya devam ederken nokta, soru işareti veya ünlem belirdiğinde tamamlanan ilk cümle erkenden çeviriye gönderilebilir.
- **Kesinti ve Boş Ekran:** Alakasız yeni metne geçilirse (benzerlik <%30) önceki bekleyen çeviri iptal edilir. Ekran boşalırsa sahne kararmalarında titremeyi önlemek için overlay **300–400 ms gecikmeli (grace period)** gizlenir.

### Modül 4: 3 Katmanlı Sıfır Maliyetli Ön Filtre (`core/zero_cost_filter.py`)
Tüm aramalar **kısa devre (short-circuit)** mantığıyla RAM üzerinden çalışır (toplam 1–2 ms). Oyun başlangıcında ilgili oyunun SQLite tablosu RAM'e yüklenir; yeni kayıtlar arka planda asenkron diske yazılır.
1. **Katman 1 — Regex Şablon Motoru:** `"Press [Key] to [Action]"`, `"Hold [Key] to [Action]"` gibi sabit oyun kalıplarını yerel fiil sözlüğüyle (JSON) anında çevirir. Eksik fiil varsa sadece fiil bir kez API'ye çevirtilip sözlüğe eklenir.
2. **Katman 2 — Otomatik Sayı Maskeleme:** Metindeki sayılar yer tutucu etikete (`<NUM>`) çevrilir. Önbellekte eşleşirse sayı geri yerleştirilip 0 krediyle döndürülür.
3. **Katman 3 — Fuzzy Önbellek:** OCR'ın tek harf hatalarını tolere etmek için `RapidFuzz` ile **%90 ve üzeri** benzerlik aranır.
- **Otomatik Öğrenme Sınırı:** Önbelleği şişirmemek için yalnızca **en fazla 8 kelimelik** kısa arayüz/bildirim metinleri API yanıtı sonrası otomatik olarak maskelenip önbelleğe kaydedilir. Her oyun için izole önbellek (en fazla 2.000–3.000 kalıp, LRU temizlik) tutulur.

### Modül 5: Multi-API Orkestrasyon, Stale Guard ve Yerel Hakem (`core/router.py`, `core/judge.py`)
- **Ön Sınıflandırıcı (Pre-Router):** 1–6 kelimelik düz metinleri tek hızlı API'ye, 7–15 kelimelik diyalogları seçili çoklu-API moduna, uzun veya sözlük terimi içeren metinleri bağlamlı güçlü LLM akışına yönlendirir.
- **3 Yürütme Stratejisi:**
  - **Kademeli İyileştirme (Varsayılan):** Hızlı API ve güçlü LLM paralel tetiklenir. Hızlı yanıt (250–350 ms) anında ekrana basılır. Güçlü LLM döndüğünde Yerel Hakem iki çıktıyı kıyaslar; benzerlik %85'in altındaysa (anlam/deyim belirgin düzeldiyse) overlay yumuşak güncellenir.
  - **Zaman Pencereli Yarış (Bounded Window):** Paralel isteklerde ilk yanıt geldiği anda **150–200 ms sabır penceresi** başlar. Yetişen yanıtlar Yerel Hakem'e girer; geç kalan beklenmez.
  - **Akıllı Tekli Yönlendirme:** Maliyet odaklı mod; metin karmaşıklığına göre tek uygun API seçer.
- **Sıra No Koruması (Stale Guard):** Her yeni OCR çıktısı artan bir `generation_id` alır. Geç dönen eski bir API yanıtının kimliği güncel kimlikle eşleşmiyorsa sonuç anında çöpe atılır.
- **Devre Kesici (Circuit Breaker):** Art arda hata (429/5xx) veren veya son 5 istekte ortalaması 1500 ms'yi aşan sağlayıcı 60 saniye geçici olarak devre dışı bırakılır.
- **Yerel Hakem (Local Judge — <2 ms):**
  - Oyun sözlüğü (Glossary) ve özel isim uyumu: **+30 puan**
  - Çevrilmemiş kaynak dil kelimesi sızıntısı: **-40 puan**
  - Anormal karakter uzunluğu oranı (%85 altı veya %135 üstü): **-30 puan**
  - LLM gevezeliği ("İşte çeviriniz:", "Not:") veya bozuk format: **-20 puan**
  - Eşitlik halinde metin tipine göre sağlayıcı önceliği (kısa metinde DeepL, hikaye diyaloğunda bağlamlı LLM).
- **Bağlam ve Sözlük:** LLM isteklerine son **5–8 repliği** tutan kayan pencere (sliding window) ve oyun profiline özel JSON terim sözlüğü eklenir.

### Modül 6: Click-Through Overlay ve Kurulum Arayüzü (`ui/`)
- **Windows Pencere Bayrakları:** `TopMost` + `WS_EX_TRANSPARENT` + `WS_EX_NOACTIVATE` (tıklamalar arkadaki oyuna geçer, oyun odağı kaybolmaz).
- **Çift Mod (`F9` Kısayolu):**
  - *Kurulum Modu:* Tıklama geçirgenliği geçici kapanır; kullanıcı **OCR Okuma Kutusu** ile **Çeviri Gösterim Kutusu** boyut ve konumunu fareyle ayarlar (isterse orijinal altyazıyı kapatacak şekilde üst üste koyar).
  - *Oyun Modu:* Çerçeveler gizlenir, pencere kilitlenir, tamamen tıklama geçirgen hale gelir.
- **Görsel Stiller:** Yarı saydam koyu bant veya kalın siyah dış çizgili (outline) yüksek kontrastlı metin seçeneği.

---

## 4. Klasör Yapısı

```text
real-time-translator/
├── config/
│   ├── default_actions.json      # Regex şablonu için temel oyun fiilleri sözlüğü
│   └── profiles/                 # Oyun bazlı ayarlar, ROI koordinatları ve glossary JSON'ları
├── core/
│   ├── capture.py                # DXcam ROI yakalama & piksel farkı kontrolü
│   ├── preprocess.py             # Maskeleme, 2x upscaling ve padding
│   ├── ocr/
│   │   ├── base.py               # BaseOCR soyut arayüzü
│   │   ├── winrt_ocr.py          # Windows Native OCR motoru
│   │   └── rapid_ocr.py          # RapidOCR (ONNX) opsiyonel motoru
│   ├── debounce.py               # Daktilo efekti 3 durumlu makine + grace period
│   ├── zero_cost_filter.py       # 3 katmanlı ön filtre (Regex, <NUM>, RapidFuzz + SQLite/RAM)
│   ├── context_manager.py        # Kayan bağlam penceresi (5-8 replik) & Glossary yükleyici
│   ├── judge.py                  # Deterministik Yerel Hakem puanlama motoru
│   └── router.py                 # Multi-API Orkestrasyon, Stale Guard ve Circuit Breaker
├── providers/
│   ├── base.py                   # BaseProvider (async translate, health metrics)
│   ├── deepl_provider.py
│   ├── gemini_provider.py
│   ├── claude_provider.py
│   ├── openai_provider.py
│   └── ollama_provider.py        # Yerel ücretsiz LLM desteği
├── ui/
│   ├── overlay.py                # Click-through şeffaf altyazı penceresi (PySide6)
│   ├── region_selector.py        # F9 ile açılan ROI ve Overlay konumlandırıcı
│   └── settings_window.py        # API anahtarları, strateji seçimi, oyun profili yönetimi
├── data/
│   └── cache.db                  # Oyun bazlı kalıcı SQLite önbellek veritabanı
├── tests/
│   ├── test_zero_cost_filter.py
│   ├── test_debounce.py
│   └── test_judge_and_router.py
├── requirements.txt
├── PRD.md
└── main.py                       # Per-Monitor DPI init, asyncio-Qt köprüsü (qasync)
```

---

## 5. Geliştirme Fazları (Uygulama Yol Haritası)

### Faz 1: Temel Çekirdek ve Görüntü-Metin Boru Hattı
- **Kapsam:** `main.py` (DPI ayarı + `qasync` event loop), `capture.py`, `preprocess.py`, `winrt_ocr.py` ve `debounce.py`.
- **Bitti Kriteri:** Ekranda seçili bir bölgedeki metin saniyede 10–15 kare taranıyor, daktilo efektiyle akan bir test metni tamamlandığında konsola yalnızca **tek bir temiz çıktı** basılıyor.

### Faz 2: Click-Through Overlay ve `F9` Konumlandırıcı
- **Kapsam:** `ui/overlay.py` ve `ui/region_selector.py`.
- **Bitti Kriteri:** `F9` ile okuma ve gösterim kutuları fareyle ayarlanıp kilitlenebiliyor; Borderless Windowed bir oyunun üstünde metin okunaklı şekilde görünürken tıklamalar oyuna sorunsuz geçiyor ve oyun odağını kaybetmiyor.

### Faz 3: 3 Katmanlı Sıfır Maliyetli Filtre ve Kalıcı Önbellek
- **Kapsam:** `zero_cost_filter.py`, `default_actions.json`, SQLite-RAM senkronizasyonu ve birim testleri (`tests/test_zero_cost_filter.py`).
- **Bitti Kriteri:** `"Press E to interact"`, `"You gained 420 XP"` ve tek harf hatalı OCR çıktıları API'ye gitmeden **2 ms altında** doğru çevriliyor.

### Faz 4: Multi-API Sağlayıcılar, Orkestrasyon ve Yerel Hakem
- **Kapsam:** `providers/` altındaki tüm istemciler, `context_manager.py`, `judge.py`, `router.py` (Progressive Refinement, Bounded Window, Stale Guard, Circuit Breaker).
- **Bitti Kriteri:** En az 2 paralel API ile Kademeli İyileştirme çalışıyor; hızlı diyalog geçişinde eski yanıtlar `generation_id` ile iptal ediliyor; sözlük terimleri korunuyor.

### Faz 5: Ayarlar Arayüzü, RapidOCR ve GitHub Paketleme
- **Kapsam:** `ui/settings_window.py`, `rapid_ocr.py` entegrasyonu, oyun profili kaydetme, `README.md` (GIF demo + kurulum rehberi) ve Nuitka/PyInstaller ile `.exe` derlemesi.
- **Bitti Kriteri:** Python kurulu olmayan temiz bir Windows ortamında `.exe` çalışıyor, kullanıcı API anahtarını girip 1 dakikada oyuna başlayabiliyor.