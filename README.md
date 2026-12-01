# Dwuwymiarowy model XY na CPU

Projekt symuluje klasyczny model XY metodą Metropolisa. `model.py` wyznacza średnią magnetyzację i energię dla kilku temperatur. `benchmark.py` porównuje czas wykonania tej samej aktualizacji spinów w wariancie sekwencyjnym i wielowątkowym.

## Spiny i energia

Na kwadratowej siatce o boku $L$ każdy spin jest jednostkowym wektorem w płaszczyźnie. W kodzie przechowujemy tylko jego kąt $\theta_i$.

$$
\mathbf{s}_i=(\cos\theta_i,\sin\theta_i),
\qquad \theta_i\in[0,2\pi).
$$

Przyjmujemy sprzężenie $J=1$ i stałą Boltzmanna $k_B=1$. Każdy spin oddziałuje z czterema sąsiadami. Indeksy zawijają się na krawędziach siatki, więc każdy spin ma sąsiada także przez brzeg.

$$
H=-\sum_{\langle i,j\rangle}\cos(\theta_i-\theta_j).
$$

W sumie każde wiązanie występuje raz. Zgodne kierunki dają energię wiązania $-1$, a przeciwne $+1$.

## Jak sąsiedzi wpływają na obrót

**Kąt obrotu losujemy. Kierunki sąsiadów wpływają na to, czy obrót przyjmiemy.** Najpierw losujemy $u$ jednostajnie z przedziału $[0,1)$ i proponujemy nowy kąt.

$$
\delta=\alpha(2u-1),
\qquad
\theta_i'=(\theta_i+\delta)\bmod 2\pi.
$$

Domyślnie `MAX_ROTATION`, czyli $\alpha$, wynosi $\pi/2$. Proponowany obrót mieści się więc w zakresie od $-90^\circ$ do $90^\circ$.

Zmiana kąta $\theta_i$ dotyczy tylko czterech wiązań wychodzących ze spinu $i$. Dla każdego sąsiada $j$ odejmujemy energię starego wiązania od energii po obrocie. Oznaczając zbiór czterech sąsiadów przez $\mathcal{N}(i)$, otrzymujemy

$$
\Delta E =
\sum_{j\in\mathcal{N}(i)}
\left[
\cos(\theta_i-\theta_j)
-
\cos(\theta_i'-\theta_j)
\right].
$$

Reguła Metropolisa określa prawdopodobieństwo przyjęcia propozycji w temperaturze $T$.

$$
P(\text{przyjęcia}) =
\begin{cases}
1, & \Delta E\leq 0,\\
\exp(-\Delta E/T), & \Delta E>0.
\end{cases}
$$

Przy $\Delta E>0$ losujemy drugą, niezależną liczbę $v$ z $[0,1)$. Jeśli $v<\exp(-\Delta E/T)$, zapisujemy nowy kąt. W przeciwnym razie spin zachowuje dotychczasowy kierunek. Przy wyższej temperaturze częściej przechodzą obroty zwiększające energię.

**Przykład.** Jeżeli wszyscy czterej sąsiedzi mają kąt $0^\circ$, a spin proponujemy obrócić z $90^\circ$ na $30^\circ$, to

$$
\Delta E=4\left(\cos 90^\circ-\cos 30^\circ\right)=-2\sqrt{3}.
$$

Energia spada, więc obrót przyjmujemy zawsze. Wzór na $\Delta E$ jest zaimplementowany w funkcji `_half_sweep()` w [model.py](model.py).

## Równoległa aktualizacja spinów

Kolor pola wyznacza parzystość sumy jego indeksów. Dla parzystego $L$ wszyscy bezpośredni sąsiedzi mają przeciwny kolor, również przez periodyczny brzeg. W ramach jednej fazy wątki Numba aktualizują tylko pola wybranego koloru i odczytują kąty z drugiego. Po zakończeniu fazy następuje zamiana kolorów. Dwie fazy tworzą jeden pełny przebieg, czyli jedną próbę aktualizacji na spin.

## Średnia magnetyzacja

W każdej mierzonej konfiguracji sumujemy wektory spinów i obliczamy moduł magnetyzacji na spin. Dla $N=L^2$ i $K$ pomiarów w łańcuchu dostajemy

$$
m=\frac{1}{N}\sqrt{
\left(\sum_i\cos\theta_i\right)^2+
\left(\sum_i\sin\theta_i\right)^2},
\qquad
\overline{m}=\frac{1}{K}\sum_{k=1}^{K}m_k.
$$

Domyślnie dla każdej temperatury uruchamiamy 8 niezależnych łańcuchów po 20 000 przebiegów. Pierwsze 2 000 przebiegów służy do rozgrzewki. Dalej mierzymy co 5 przebiegów, co daje 3 600 pomiarów na łańcuch. CSV zawiera średnią z wyników łańcuchów i błąd standardowy obliczony z ich średnich.

## Uruchomienie

```bash
uv sync --locked
uv run --locked python model.py
uv run --locked python benchmark.py
```

Ustawienia zmienisz w stałych na początku skryptów. Wyniki trafiają do katalogu `results/`.

| Plik | Zawartość |
|---|---|
| `magnetization.csv` | Magnetyzacja, energia na spin i ich błędy standardowe dla każdej temperatury |
| `spin_configurations.png` i `spin_configurations_T_*.png` | Kierunki spinów pierwszego łańcucha przed pierwszą aktualizacją i po ostatnim przebiegu, razem i osobno dla każdej temperatury |
| `benchmark.csv` i `scaling.png` | Czasy wykonania, przyspieszenie, efektywność i metryka Karpa–Flatta w zależności od liczby wątków |
