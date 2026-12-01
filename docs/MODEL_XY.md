# Model XY krok po kroku

Zadanie polega na zasymulowaniu siatki oddziałujących ze sobą spinów, równoległym wykonaniu aktualizacji na CPU i wyznaczeniu średniej magnetyzacji. Magnetyzacja mówi, w jakim stopniu spiny wskazują wspólny kierunek. Animacja pozwala zobaczyć, jak układ zmienia się między pełnymi przebiegami. Osobny skrypt mierzy, ile czasu można zyskać dzięki dodatkowym wątkom. [Treść zadania](TASK.md)

## 1. Co znajduje się na siatce

Spin można sobie wyobrazić jako strzałkę jednostkowej długości. W modelu Isinga każda strzałka ma dwa możliwe zwroty, oznaczane jako −1 i +1. W modelu XY może obracać się w płaszczyźnie. Jej kierunek opisuje kąt `θ` od 0 do 2π radianów. Na przykład `θ = 0` oznacza strzałkę w prawo, a `θ = π/2` oznacza strzałkę w górę. Program zapisuje kąty w tablicy NumPy `angles` o wymiarach `L × L`. Domyślnie losuje początkowe kąty jednostajnie. Ustawienie `ORDERED_START = True` zaczyna od samych zer, czyli od strzałek w prawo.

Każdy spin oddziałuje z czterema bezpośrednimi sąsiadami. Indeksy wierszy i kolumn zawijają się na brzegach. Dla komórki w pierwszej kolumnie sąsiadem po lewej jest więc komórka z ostatniej kolumny tego samego wiersza. Dzięki takim **warunkom periodycznym** każdy spin ma taki sam zestaw relacji z otoczeniem.

Energia jednej pary sąsiadów wynosi `−cos(θ₁ − θ₂)`. Dwie zgodne strzałki mają energię −1, prostopadłe mają 0, a przeciwnie skierowane mają +1. Im więcej sąsiadów wskazuje podobny kierunek, tym niższa jest energia siatki. Program używa jednostek, w których siła oddziaływania pary i stała Boltzmanna mają wartość 1. [Implementacja modelu](../model.py)

## 2. Jak przebiega jedna aktualizacja

Program używa algorytmu Metropolisa. Jest to metoda Monte Carlo, czyli metoda próbkowania oparta na losowaniu. Funkcja `_half_sweep()` dla każdego spinu w aktualizowanej grupie wykonuje następujące kroki.

1. Z wcześniej wylosowanej liczby `u` z przedziału od 0 do 1 wyznacza proponowany obrót. Wzór `max_rotation × (2u − 1)` daje przy domyślnej konfiguracji zakres od −π/2 do +π/2, czyli od −90° do +90°.
2. Oblicza `ΔE = energia po obrocie − energia przed obrotem`. Zmienić mogą się tylko cztery wiązania dotykające tego spinu.
3. Przyjmuje obrót, jeżeli `ΔE ≤ 0`. Gdy `ΔE > 0`, przyjmuje go z prawdopodobieństwem `exp(−ΔE/T)`, gdzie `T` oznacza temperaturę. Program porównuje tę wartość z drugą liczbą wylosowaną z przedziału od 0 do 1.
4. Po przyjęciu obrotu zapisuje nowy kąt modulo 2π. Po odrzuceniu zostawia bieżący kąt.

Przykład. Spin i jego czterej sąsiedzi wskazują w prawo. Obrót spinu o 60° zmienia energię każdego wiązania z −1 na −0,5, więc `ΔE = 2`. Przy `T = 1` prawdopodobieństwo przyjęcia wynosi około 13,5%. Przy `T = 0,5` spada do około 1,8%. Wyższa temperatura ułatwia przyjmowanie obrotów, które pogarszają lokalne uporządkowanie.

**Pełny przebieg** to jedna próba aktualizacji każdego spinu na siatce. Numer przebiegu porządkuje stany symulacji i klatki filmu. Odzwierciedla liczbę wykonanych aktualizacji Monte Carlo. [Reguła aktualizacji w kodzie](../model.py)

## 3. Dlaczego aktualizacje można wykonać równolegle

Gdy dwa sąsiednie spiny zmieniają się jednocześnie, wynik odczytu kąta sąsiada może zależeć od tego, który wątek wykona zapis pierwszy. Program dzieli więc pola na dwie grupy według parzystości sumy indeksów wiersza i kolumny. Powstaje szachownica.

```text
0 1 0 1
1 0 1 0
0 1 0 1
1 0 1 0
```

Wszystkie cztery sąsiadujące pola mają kolor przeciwny. Ta własność zachowuje się po zawinięciu siatki, jeśli `L` jest parzyste. Dlatego kod przyjmuje parzyste rozmiary od 4 wzwyż.

Metoda `Simulation.sweep()` zaczyna od wylosowania dwóch tablic liczb. Jedna dostarcza propozycje obrotu, druga służy do decyzji o przyjęciu. Następnie metoda wykonuje dwie fazy.

1. Wątki aktualizują pola koloru 0, czytając kąty pól koloru 1.
2. Po zakończeniu całej pierwszej fazy wątki aktualizują pola koloru 1, czytając zaktualizowane już pola koloru 0.

W każdej fazie wątek zapisuje kąt we własnej komórce i czyta kąty z grupy, która w tej fazie pozostaje stała. NumPy wypełnia bufory liczb losowych przed rozpoczęciem tych faz. Numba kompiluje tę samą funkcję aktualizacji w dwóch wariantach. `serial_half_sweep` wykonuje pracę kolejno, a `parallel_half_sweep` może rozdzielić wiersze pomiędzy wątki dzięki `prange` i `parallel=True`. Symulacja magnetyzacji standardowo używa do czterech wątków. Temperatury i łańcuchy są obsługiwane kolejno. [Podział pracy w kodzie](../model.py)

## 4. Jak program wyznacza średnią magnetyzację

Najpierw `observables()` zamienia kąt każdego spinu na współrzędne jednostkowej strzałki `(cos θ, sin θ)`. Dodaje składowe poziome do `mx`, a pionowe do `my`. Moduł magnetyzacji na jeden spin to długość wypadkowej podzielona przez liczbę spinów, czyli `sqrt(mx² + my²) / L²`. Wynik 1 oznacza, że wszystkie strzałki wskazują wspólny kierunek. Przeciwne strzałki znoszą się w sumie i zmniejszają wynik. Na przykład siatka z jednakową liczbą strzałek w prawo i w lewo ma magnetyzację 0.

Program mierzy też energię na spin. Przy jej obliczaniu z każdego pola zlicza wiązanie z prawym i dolnym sąsiadem. W ten sposób każde wiązanie siatki wchodzi do całkowitej energii raz. Otrzymaną sumę dzieli przez `L²`. [Obliczanie obserwabli](../model.py)

Funkcja `measure()` dla każdej temperatury przeprowadza osiem **łańcuchów**, czyli osobnych symulacji z odrębnymi strumieniami liczb losowych wyprowadzonymi z ziarna 2026. Siatka ma 32 × 32 pola. Każdy łańcuch wykonuje 20 000 pełnych przebiegów.

1. Pierwsze 2 000 przebiegów stanowi **rozgrzewkę**. To czas, w którym układ może odejść od losowej konfiguracji początkowej. Pomiary zaczynają się po tym etapie.
2. W pozostałych 18 000 przebiegów program mierzy magnetyzację i energię co piąty przebieg. Pierwszy zapis przypada na przebieg 2 005, a ostatni na 20 000. Daje to 3 600 pomiarów na łańcuch. Kolejne próbki z tego samego łańcucha mogą być nadal ze sobą powiązane.
3. Dla każdego łańcucha program uśrednia wartości magnetyzacji i energii. W przypadku magnetyzacji najpierw oblicza długość wypadkowej w każdej próbce, następnie uśrednia te długości. Dzięki temu zmiana kierunku całej siatki w czasie sama w sobie nie obniża wyniku.
4. Funkcja `summarize()` uśrednia osiem średnich łańcuchów. Błąd standardowy oblicza jako odchylenie standardowe tych ośmiu średnich, z korektą `ddof=1`, podzielone przez √8. Opisuje on dokładność oszacowania wynikającą z rozrzutu między łańcuchami. Ocena, czy rozgrzewka była wystarczająca, wymagałaby dodatkowego sprawdzenia.

Zapisane wyniki dla siatki 32 × 32, po zaokrągleniu:

| Temperatura | Średnia magnetyzacja | Błąd standardowy magnetyzacji | Średnia energia na spin |
| ---: | ---: | ---: | ---: |
| 0,5 | 0,83965 | 0,00091 | −1,72988 |
| 0,9 | 0,65807 | 0,00196 | −1,44018 |
| 1,5 | 0,08660 | 0,00039 | −0,77904 |

Przy T = 0,5 strzałki mają wyraźny wspólny kierunek, a przy T = 1,5 wypadkowa jest mała. W tym zestawie pomiarów wyższej temperaturze towarzyszą niższa magnetyzacja i wyższa energia. Są to wyniki dla trzech temperatur na jednej skończonej siatce. [Dane magnetyzacji](../results/magnetization.csv)

## 5. Co pokazują wykresy i animacja

Skrypt `model.py` zapisuje tabelę wyników oraz rysunki ze strzałkami. Rysunki przedstawiają początek i koniec pierwszego łańcucha dla każdej temperatury. Wartość `|m|` w tytule wykresu dotyczy konkretnego stanu widocznego na rysunku. Tabela CSV podaje średnią z pomiarów ze wszystkich ośmiu łańcuchów.

![Stan początkowy i końcowy spinów dla temperatury 0,5](../results/spin_configurations_T_0.5.png)

Skrypt `animation.py` odtwarza pierwszy łańcuch z tym samym ziarnem dla każdej z trzech temperatur. Dla każdej zapisuje osobny plik MP4. Klatka początkowa pokazuje stan przed pierwszym przebiegiem, a później przypada jedna klatka na każdy pełny przebieg. Łącznie daje to 20 001 klatek na temperaturę. Kolor piksela koduje kąt strzałki przy użyciu palety `plasma`. Kąty blisko 0 i 2π opisują niemal ten sam kierunek, ale leżą na przeciwległych krańcach tej skali kolorów. Tempo 60 klatek na sekundę służy do odtwarzania filmu. [Skrypt animacji](../animation.py)

## 6. Co mierzy benchmark

`benchmark.py` używa tej samej klasy `Simulation` i większej siatki 256 × 256 przy T = 1,0. Najpierw mierzy wersję szeregową jako punkt odniesienia. Następnie uruchamia wariant równoległy z 1, 2, 4 i 8 wątkami w miarę dostępności w Numba. Pomiar wariantu równoległego z jednym wątkiem pokazuje koszt trybu równoległego bez podziału pracy pomiędzy różne wątki.

Każdy wariant ma pięć prób z tym samym ziarnem. Przed włączeniem stopera skrypt tworzy siatkę i wykonuje jeden pełny przebieg. To pozwala wykonać ewentualną pierwszą kompilację Numba poza mierzonym odcinkiem. Stoper obejmuje kolejne 100 pełnych przebiegów, w tym generowanie liczb losowych i aktualizację obu kolorów. Wynikiem jest mediana z pięciu czasów. Benchmark zapisuje wykres i CSV po zebraniu wszystkich czasów, a magnetyzację oblicza osobno `model.py`. [Kod benchmarku](../benchmark.py)

| Miara | Jak ją czytać |
| --- | --- |
| Przyspieszenie `S(p) = t_szeregowy / t_p` | `p` to liczba wątków. Wartość 2 oznacza dwukrotnie krótszy czas. Idealne przyspieszenie to `p`. |
| Efektywność `E(p) = S(p) / p` | Ułamek idealnego przyspieszenia dla danej liczby wątków. Przy czterech wątkach i przyspieszeniu 2,66 efektywność wynosi około 67%. |
| Metryka Karpa–Flatta `e(p) = (1/S(p) − 1/p) / (1 − 1/p)` | Zmierzone przyspieszenie przeliczone na efektywny udział pracy szeregowej. Uwzględnia też skutki narzutów, np. synchronizacji. Wzór stosuje się dla `p > 1`. |

W zapisanym pomiarze 100 przebiegów trwało około 0,386 s szeregowo, 0,145 s przy czterech wątkach i 0,122 s przy ośmiu. Cztery wątki dały przyspieszenie 2,66, a osiem dało 3,16. Osiem wątków skróciło czas względem czterech, a efektywność spadła z 67% do 40%. Te liczby opisują zapisany pomiar dla konkretnej siatki i środowiska. [Dane benchmarku](../results/benchmark.csv)

![Przyspieszenie, efektywność i metryka Karpa–Flatta w funkcji liczby wątków](../results/scaling.png)

## 7. Jak odtworzyć wyniki

Z katalogu głównego projektu uruchom odpowiednie polecenie. Skrypty zapisują wyniki w `results/`. Parametry symulacji i benchmarku znajdują się na początku odpowiednich plików.

| Polecenie | Wynik |
| --- | --- |
| `uv run model.py` | `magnetization.csv`, zbiorczy `spin_configurations.png` oraz wykres dla każdej temperatury. |
| `uv run benchmark.py` | `benchmark.csv` i `scaling.png`. |
| `uv run animation.py` | Pliki `spin_evolution_T0_5.mp4`, `spin_evolution_T0_9.mp4` i `spin_evolution_T1_5.mp4`. Polecenie wymaga FFmpeg w `PATH`. |
