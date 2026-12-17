# Leírás

A thesis_project gyökérkönyvtárban 2 fő almappát találhatunk: data és project.

## 1. data

A data könyvtárön belül találjuk a tumor típusok almappáit, amelyek üresen állnak mert a wsi képek egyenként akár 1 GB-ot is lefoglalhatnak de az adatbázis elérhető az online. Azért tettem hozzá öket üresen is hogy lássuk a projekt strukturát.

## 2. project

A project könyvtár tartalmazza a projekt forráskódját, amely három fő részre osztható: preprocess, training és inference.

### 2.1. preprocess:

- opensltile.py: wrapper amely tile-okra vágja a wsi bigTiff képeket

### 2.2. training:

- train.py: model training algoritmus
- modell/: resnet és convnext mappák. Üresek mert a tanítot modellek nagyon nagy méretűek de elérhetők ezen a linken:
  https://www.comet.com/noori-maria/mitodest/view/new/panels <br>
  A tanításoknál az "Assets & Artifacts" fülnél elérhetjük a modelleket.
- model.py: a tanítás itt történik.
  A tanítást el lehet kezdeni a terminálból ehhez kettő paramétert kell megadni:<br>

      1.  tumor ID:
        0 - breast cancer,
        1 - human melanoma,
        2 - neuroendocrine tumor,
        3 - general
      2.  model backbone:
        1, res, true, resnet -> ResNet-50 más esetben pedig ConvNeXt

      pl.:
      model.py 1 1 --> human melanoma képek, ResNet-50 backbone
      model.py 2 0 --> neuroendocrine tumor képek, ConvNeXt backbone
      model.py --> breast cancer képek, ResNet-50 backbone (default)

  Ami történik:
  A képek szétosztodnak 70%-15%-15% osztásban utána a train és val szettre meghívódik a tile wrapper majd a Dataloader. Ezután a megfelelő modell meghívódik és elkezi a tanítást. Epoch számra 300 van beállítva de lehet rajta változtatni. A legjobb model elmentődik és frissül ha javul a model + miden 50 epoch-nál is le van mentve a model biztonság kedvéért.
  A comet ML (AI observability platform) itt meg van hívva.

### 2.3. infernece:

- test.py: itt van a tesztléshez szükséges algoritmus
- 2 json file az én teszteléseim eredményeit tartalmazza (a fenti linken a test-el kezdődő experimentek a tesztjem itt is megtalálhatók a teszt eredmények + megnézhetjük a conusion matrixot)
- - evaluate.py: itt folyik a tesztelés. A tesztelést el lehet indítani a terminálból 3 paraméter megadásával:<br>

        1. model ID (tanított modellek):
          0 - breast cancer,
          1 - human melanoma,
          2 - neuroendocrine tumor,
          3 - general
        2. data ID: -||-
        3. backbone: 1, res, true, resnet -> ResNet-50 más esetben pedig ConvNeXt<br>

        pl.:
        evaluate.py 1 1 1 --> human melanoma modell, human melanoma képek, ResNet-50 backbone<br>
        evaluate.py 2 3 0 --> neuroendocrine tumor modell, general képek, ConvNeXt backbone<br>
        evaluate.py --> breast cancer modell, breast cancer képek, ResNet-50 backbone (default)

  Ami történik:
  A megfelelő modellek inicializálodnak és a tanított modellek súlyai betöltődnek majd a test.py-ban lévő algoritmust meghívva tesztelve lesznek. Eredményül Precision, Recall, F1 metrikákat és egy confusion matrix-ot kapunk, amelyek JSON fáljba lementődnek (kivéve a cm).
  A comet ML (AI observability platform) itt meg van hívva.

! A model.py és az evaluate.py fájlokban az annotáció és a képek elérési útvonala az én lokális gépemhez van igazítva úgyhogy azt módosítani kell. Az annotációs fájl, MIDOGpp_subtyping.json a projekt győkérkönyvtárában található. A WSI képeket letöltésük után érdemes az üres mappákhoz igazodva elhelyezni amelyben a separating_data-py segíthet. Emellett a tumor mappa neve helyett a kódban a "tumor" válozót kell behelyetesíteni helyes működéshez.

! pyvips python csomag importálása mellett szükséges még a natív libvips könyvtár telepítése is.
Windows esetén esetén ezen az oldalon lehet letölteni: https://github.com/libvips/libvips/releases <br>
Majd kicsomagolás után a bin mappát a PATH környezeti válozóhoz kell adni.<br>
A többi operációs rendzser esetében a telepítés terminálból is lehetséges.
