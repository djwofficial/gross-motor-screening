# Label observasi belum menaikkan macro-F1 lompat

**Jawaban singkat: dari semua cara yang kami uji, tidak ada yang membuat label observasi menaikkan macro-F1 Task 3 sampai batas tim.** Batasnya adalah naik minimal +0,02 dan lebih baik di 18 dari 25 fold. Hasil terbaik adalah 0,558 menjadi 0,567 (+0,009, lebih baik di 17 dari 25 fold). Hasil itu pun butuh orang yang mengisi 8 label untuk setiap lompatan, juga saat aplikasi dipakai. Rentang kenaikannya masih memuat nol, jadi kenaikan itu belum terbukti. Literatur menunjukkan label tambahan kadang membantu, tetapi kami tidak menemukan bukti untuk kasus seperti ini: random forest, data kerangka tubuh, dan kurang dari 1.000 contoh. Teori hanya bisa bilang kapan kenaikan masuk akal. Untuk membuktikannya, model tetap harus dilatih ulang dan diuji. Langkah berikutnya yang paling berguna adalah mengukur seberapa konsisten penilai manusia, lalu memperbaiki ukuran jarak lompat.

*Istilah.* **F1** menggabungkan ketepatan dan kelengkapan tebakan untuk satu kelas. **Macro-F1** adalah rata-rata F1 Bad, Good, dan Perfect dengan bobot sama. **Random forest** adalah gabungan banyak pohon keputusan. **Fold** adalah satu bagian data yang dipakai bergantian sebagai data uji. Anak yang sama tidak pernah ada di data latih dan data uji sekaligus.

## Literatur: label kadang membantu, tetapi tidak selalu

*Bagian ini berisi hasil terbitan, bukan hasil kami.*

**Label sebagai tugas tambahan** punya bukti paling menjanjikan untuk data kecil. Model belajar menebak skor dan label sekaligus. Pada video loncat indah dengan 140 klip latih, korelasi peringkat naik dari 64,17 ke 68,16 ([Parmar & Morris 2019](https://ar5iv.labs.arxiv.org/html/1904.04346)). Namun, pada data penuh, menambah tugas teks komentar saja justru menurunkannya dari 89,60 ke 88,78 ([sumber sama](https://arxiv.org/pdf/1904.04346)). Modelnya jaringan saraf video, bukan random forest.

**Menebak label dulu, lalu skor** memberi hasil campuran. Cara ini sedikit memperkecil kesalahan pada rontgen lutut (0,441 menjadi 0,418), tetapi memperbesar kesalahan pada pengenalan burung (0,175 menjadi 0,243) ([Koh dkk. 2020](https://arxiv.org/pdf/2007.04612)).

**Label hanya saat latihan** berarti model "guru" melihat label, lalu mengajari model "murid" yang tidak melihatnya. Pada tabel kecil berisi 284 sampai 649 baris, satu studi melaporkan AUC naik sekitar 0,01 sampai 0,08† ([Yan dkk. 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10679679/)). AUC mengukur kemampuan mengurutkan kasus, jadi bukan macro-F1. Pemeriksaan ulang pada empat tabel nyata, yang umumnya jauh lebih besar, tidak menemukan kenaikan. Dalam beberapa kasus, mengganti info tambahan dengan nol bekerja sama baiknya ([Provodin dkk. 2024](https://arxiv.org/html/2408.14319v1)). Karena itu kami memakai kontrol label acak.

† *Angka ini dibaca lewat alat peringkas halaman, bukan langsung dari tabel aslinya. Cek sumbernya sebelum dikutip. Tanda yang sama berlaku di bawah.*

## Uji kami: tidak ada cara yang lolos +0,02

*Bagian ini berisi hasil uji kami, 20 Desember 2026, hanya grup B, dibagi per anak. Sumber: `research_notes/Menaikkan macro F1 dengan label/own_tests.md`.*

**Split slide** adalah pembagian fold di balik angka 0,558. **Split acak** mengulang uji dengan pembagian lain; model dasarnya mendapat sekitar 0,54. **Kontrol acak** memakai metode yang sama, tetapi labelnya dipasang ke klip yang salah. Kalau kontrol sama bagusnya, kenaikan itu bukan berasal dari isi label.

| Cara memakai label | Split slide (rentang 95%) | Split acak (rentang 95%) | Kontrol acak: slide / acak |
|---|---|---|---|
| Orang mengisi 8 label, juga di aplikasi | +0,009 (−0,008 s.d. +0,023) | +0,010 (tidak dicatat) | −0,002 / tidak dicatat |
| Label ditebak dari 17 fitur, lalu skor | −0,004 (−0,018 s.d. +0,010) | +0,014 (−0,001 s.d. +0,029) | −0,010 / −0,005 |
| Label ditebak dari pose mentah | −0,012 (−0,036 s.d. +0,008) | +0,002 (−0,013 s.d. +0,018) | −0,014 / −0,001 |
| Satu forest belajar skor dan label | −0,005 (−0,025 s.d. +0,017) | +0,005 (−0,010 s.d. +0,021) | −0,005 / **+0,011** |
| Klip latih yang meragukan diberi bobot kecil | −0,004 (−0,022 s.d. +0,012) | +0,009 (−0,003 s.d. +0,019) | −0,006 / +0,008 |
| Guru ke murid | −0,014 (−0,041 s.d. +0,007) | 0,000 (−0,017 s.d. +0,015) | −0,017 / −0,005 |
| Guru ke murid + bobot kelas disetel | +0,005 (−0,019 s.d. +0,027) | +0,014 (0,000 s.d. +0,027) | +0,004 / +0,011 |
| 5 fitur baru (kaki bersama, jarak/tinggi badan) | −0,019 (−0,052 s.d. +0,010) | +0,005 (−0,013 s.d. +0,019) | tidak berlaku |

*Kenaikan = rata-rata antar-fold. Rentang = hasil mengambil ulang sampel anak, dengan F1 gabungan.*

**Di split slide, semua rentang memuat nol.** Di split acak, tidak ada rentang yang tercatat jelas di atas nol. Dua petunjuk terbaik tanpa pengisian manual sama-sama +0,014 di split acak, masih di bawah batas +0,02. Yang pertama, menebak label dari 17 fitur, lebih baik daripada kontrolnya, tetapi turun di split slide. Yang kedua, guru ke murid dengan bobot kelas disetel, batas bawahnya tepat menyentuh nol (+0,000 setelah dibulatkan) dan lebih baik di 35 dari 50 fold. Tetapi kontrol label acaknya naik hampir sama (+0,011), jadi kenaikannya sebagian besar bukan dari isi label. Ada peringatan lain. Pada forest yang belajar skor dan label, **label yang salah pasang justru naik +0,011** di split acak, lebih tinggi daripada label asli.

Cara tanpa label juga belum lolos. Menyetel bobot kelas memberi −0,004 di split slide. Metode yang memakai urutan Bad-Good-Perfect memberi −0,055. Gabungan tiga jenis model memberi −0,002 di split slide dan +0,015 di split acak, dengan rentang yang masih memuat nol. Kami mencoba lebih dari 15 varian, jadi hasil yang terbaik bisa tampak bagus karena kebetulan. Metode khusus dari Yan dkk. belum kami uji.

## Kenapa label tidak banyak menolong

*Bagian ini adalah kesimpulan kami dari uji dan literatur, kecuali yang diberi tautan.*

**Label tidak membawa informasi baru.** Label dibuat dengan melihat stick figure dari titik tubuh yang sama dengan yang dipakai model. Label masih bisa menangkap hal yang hilang dari 17 fitur, tetapi saat label aslinya diberikan langsung pun kenaikannya hanya +0,009. Label hasil tebakan sulit melampaui itu.

**Label masih berisik.** Saat ini hanya label "kaki lepas landas bersama" yang cukup konsisten untuk jadi acuan. Teori mendukung label tambahan kalau label itu jauh lebih bersih daripada skor yang ditebak ([Koh dkk. 2020](https://arxiv.org/pdf/2007.04612)).

**Masalah utamanya ada di batas Good dan Perfect.** Sebanyak **59% kesalahan model** adalah tertukarnya dua kelas ini. F1 split slide adalah Bad 0,60, Good 0,30, dan Perfect 0,77. Menurut aturan dataset, Good berarti bisa melompat dengan kaki bersama, sedangkan Perfect berarti bisa melompat *jauh* dengan kaki bersama ([Kim dkk. 2023](https://doi.org/10.1093/gigascience/giad039)). Aturan itu tidak memberi batas dalam sentimeter. Makalahnya juga tidak melaporkan tingkat kesepakatan penilai ([Kim dkk. 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10220505/)), jadi nilai tertinggi yang realistis belum diketahui.

**Datanya kecil.** Ada sekitar 366 lompatan dari 103 anak, dan hanya sekitar 60 yang Bad. Simulasi kami menunjukkan satu angka macro-F1 punya simpangan baku sekitar 0,03 hanya karena kebetulan. Menambah anak latih dari 60 ke 80 juga tidak menaikkan hasil (0,555 dan 0,553).

Sebagai konteks, studi terdekat menilai empat gerakan lain pada balita dengan tiga kelas yang sama dan mendapat F1 0,60 sampai 0,72†. Kelas tengahnya juga sulit dipisahkan ([JMIR 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC10918544/)). Itu bukan patokan langsung, karena gerakan, usia, dan modelnya berbeda, dan cara merata-ratakan F1 tidak disebut.

## Langkah berikutnya, dari yang paling layak

*Urutan ini adalah penilaian kami. Tidak satu pun dijanjikan menaikkan macro-F1.*

1. **Laporkan hasil ini apa adanya (biaya sangat rendah, manfaat pasti).** Tulis 0,558, F1 per kelas, rentang per anak, jumlah varian yang dicoba, dan bahwa label belum membantu. Jangan memakai angka 0,757 sebagai kemajuan. Angka itu berasal dari soal dua kelas yang lebih mudah, yaitu Bad lawan sisanya.
2. **Ukur kesepakatan manusia (biaya sedang, informasi paling berharga).** Perjelas aturan label dulu. Lalu minta dua orang lagi menilai sekitar 60 sampai 100 lompatan, termasuk semua yang Bad, tanpa melihat skor asli. Minta mereka memberi label dan skor. Ukuran sampel ini tebakan kami. Pada tes lain yang mirip, dua penilai hanya mencapai kappa 0,39 untuk lompat horizontal; kappa adalah kesepakatan setelah faktor kebetulan dikurangi ([Rintala dkk. 2017](https://jyx.jyu.fi/bitstream/handle/123456789/54823/reliability%20ms%20resubmitted%20august%2026%202016.pdf?sequence=1)). Kalau orang juga sering berbeda soal Good dan Perfect, mengganti model bukan solusi utama.
3. **Perbaiki ukuran jarak (biaya sedang, peluang belum pasti).** Jarak adalah inti aturan Perfect. Lima fitur baru, termasuk jarak dibagi tinggi badan, sudah diuji dan belum membantu. Jadi, jangan mengulang rumus serupa. Data dataset yang kami punya hanya titik tubuh, tanpa video, jadi jarak dalam sentimeter tidak bisa dihitung ulang dari sana. Pita ukur di lantai hanya bisa dipakai untuk rekaman baru. Pada orang dewasa, memetakan titik lantai menurunkan kesalahan jarak dari 4,35 cm ke 0,71 cm† ([Sci Rep 2026](https://pmc.ncbi.nlm.nih.gov/articles/PMC13153245/)).
4. **Model baru TabPFN v2: sudah diuji, tidak lolos.** Lihat bagian "Tambahan: TabPFN v2" di bawah.
5. **Pertimbangkan lebih dari satu kamera (biaya tinggi).** Rata-rata tiga kamera memberi 0,588, dibanding 0,549 untuk satu kamera. Ini selisih terbesar yang kami lihat, tetapi rentangnya tidak dicatat dan F1 Good tetap 0,29. Aplikasi sekarang hanya memakai satu kamera.

**Yang sebaiknya dilewati:** menghapus skor "mencurigakan" secara otomatis, karena data Bad terlalu sedikit, dan SMOTE (membuat contoh tiruan). Untuk model yang kuat, SMOTE tidak lebih baik daripada menggandakan contoh secara acak ([Elor & Averbuch-Elor](https://arxiv.org/pdf/2201.08528)).

## Tambahan: TabPFN v2

*Uji kami, 20 Desember 2026, pembagian per anak yang sama. Uji utama dan batas lolos ditetapkan sebelum hasil dilihat.*

| Model | Split slide (rentang 95% kenaikan) | Split acak (rentang 95% kenaikan) |
|---|---|---|
| Random forest sekarang | 0,558 | 0,541 |
| **TabPFN v2 (uji utama)** | 0,544 (−0,048 s.d. +0,016), lebih baik di 9/25 fold | 0,555 (−0,014 s.d. +0,038), 32/50 |
| TabPFN v2 tanpa penyeimbangan kelas | 0,544 (−0,058 s.d. +0,023) | 0,546 (−0,029 s.d. +0,040) |
| TabPFN v2 + forest, dirata-rata | 0,550 (−0,033 s.d. +0,015) | 0,558 (−0,004 s.d. +0,035) |
| TabPFN v2 + 8 label diisi orang | 0,570 (−0,031 s.d. +0,046), 12/25 | 0,561 (−0,017 s.d. +0,058), 35/50 |
| TabPFN v2 + label diacak | 0,538 | 0,542 |

TabPFN v2 tidak lolos batas tim. Versi dengan label yang diisi orang mendapat angka tertinggi dan mengalahkan label acak, tetapi rentangnya memuat nol, hanya lebih baik di 12 dari 25 fold, dan butuh orang yang menjawab 8 pertanyaan untuk setiap lompatan. Tidak satu pun ulangan mencapai 0,60; yang tertinggi 0,583.

## Kesimpulan

Label observasi tetap punya nilai, tetapi sebagai alat periksa: label membantu melihat apa yang dilihat orang dan apa yang luput dari fitur. Pertanyaan tim sebaiknya bergeser dari "metode label apa lagi?" ke "seberapa jelas batas Good dan Perfect bagi manusia?".

Kalimat yang aman untuk laporan: *"Kami menguji beberapa cara memakai label observasi. Tidak ada yang mencapai batas kenaikan +0,02, dan pada pembagian data utama semua rentang kenaikannya memuat nol."* Model ini tetap alat bantu skrining, bukan alat diagnosis.
