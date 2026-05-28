# Local-Gradio-Repo
Хувийн компьютер дээр ажиллуулах хувилбар
# Локал демо ажиллуулах заавар

Элэг ба хавдрын 3D сегментчлэлийн демог компьютер дээр ажиллуулах алхмууд.

## 1. Файлын бүтэц

Эцсийн бүтэц ийм байх ёстой:

```
liver-demo/
├── app.py
├── models.py
├── requirements.txt
├── models/
│   ├── unet.pth
│   ├── trans_unet.pth
│   └── diff_unet.pth
└── data/
    ├── Dataset_df.csv
    └── (зургийн хавтаснууд)
```

## 2. Python орчин бэлдэх

Компьютерт Python 3.10 ба түүнээс дээш суусан байх шаардлагатай.
`Local Gradio Demo` хавтас дотор cmd эсвэл PowerShell нээгээд:

```
pip install -r requirements.txt
```

## 3. Ажиллуулах

```
python app.py
```

Амжилттай run хийсэн бол ийм мөр гарна:

```
Running on local URL:  http://...............
```

Тэр хаягийг браузерт хуулж нээ. Демо ажиллана:
study сонгоод "3D гаргах" товч дарж, 4 интерактив 3D дүрс үзнэ.

## Алдаа гарвал

- `ModuleNotFoundError` → `pip install -r requirements.txt` дахин ажиллуул.
- `FileNotFoundError: data/Dataset_df.csv` → `data/` хавтас зөв байрлаагүй.
- `unet.pth олдсонгүй` → `models/` доторх .pth файлын нэр шалга
  (`unet.pth`, `trans_unet.pth`, `diff_unet.pth` байх ёстой).
