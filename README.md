# Reconhecimento de espécies de folhas

Programa em C++17 que encontra as folhas em fotos de fundo claro, desenha a fronteira de cada uma e reconhece a espécie com uma rede neural: Folhado, Araçá, Quaresmeira, Pessegueiro, Coleus ou Uva do mato.

## Requisitos (Ubuntu/Debian)

```bash
sudo apt update
sudo apt install g++ make pkg-config libopencv-dev
```

## Compilar e rodar

```bash
make comp
make run
```

As fotos devem estar em formato `.bmp`, na pasta `imagens/`. Os resultados são gravados em `saida/`.

## Outros modos

| Comando | O que faz |
|---|---|
| `./main imagens/foto.bmp` | Analisa uma imagem (Enter avança, Esc para) |
| `./main --lote` | Analisa todas as imagens de `imagens/` |
| `./main --treinar` | Treina a rede com `rotulos_grupos.csv` e grava `modelo_rna.txt` |
| `./main --agrupar` | Agrupa folhas parecidas para rotulagem |
| `./main --aplicar-grupos` | Gera `rotulos_grupos.csv` a partir dos grupos |

Sem `modelo_rna.txt`, as folhas são apenas numeradas.

Opções: `-t N` (limiar da segmentação, padrão 128), `--modelo-rna arquivo` (outro modelo) e `--dist X` (distância do agrupamento, 0 = automático).

## Treinar do zero

1. Rode `./main --agrupar`.
2. Veja as imagens `saida/grupo_NN.bmp` e preencha a coluna `especie` de `saida/especies_grupos.csv`.
3. Rode `./main --aplicar-grupos`.
4. Rode `./main --treinar`.

Não rode `--agrupar` de novo sem antes copiar o arquivo preenchido, pois ele é sobrescrito.

## Arquivos

| Arquivo | Função |
|---|---|
| `main.cpp` | Argumentos e modos de execução |
| `pipeline.cpp` | Segmentação e fronteira |
| `imagem.cpp` | Abre, exibe e salva imagens (OpenCV) |
| `desenho.cpp` | Escreve textos sobre as imagens |
| `descritores.cpp` | 25 medidas de forma e cor por folha |
| `reconhecimento.cpp` | Lista de espécies e leitura dos rótulos |
| `rna.cpp` | Rede neural |
| `classificador.cpp` | Reconhecimento, treino e avaliação |
| `agrupamento.cpp` | Agrupamento para rotulagem |

O `main.cpp` inclui os demais com `#include`, portanto só ele é compilado.
