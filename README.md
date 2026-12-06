## Parte 2 do trabalho de Processamento de Imagens Digitais: reconhecer espécies de folhas

- Instalação das dependências (Ubuntu/Debian):

```bash
sudo apt update
sudo apt install g++ make pkg-config libopencv-dev
```

- Compilação (ajustar a versão de opencv4 caso necessário):

```bash
g++ -std=c++17 -O2 main.cpp -o main $(pkg-config --cflags --libs opencv4)
```

- Segunda opção de compilação:

```bash
g++ main.cpp -o main $(pkg-config --cflags opencv5) -lopencv_highgui -lopencv_imgcodecs -lopencv_core -lopencv_imgproc
```

- Uso:

Especificação do caminho da imagem (usa limiar 128):

```bash
./main
./main imagens/folha01.bmp
```

Análise da imagem usando um valor de limiar específico:

```bash
./main -t 100 imagens/folha01.bmp
```

Análise de todas as imagens presentes no diretório "imagens" (usa limiar 128):

```bash
./main --lote
```

Análise de todas as imagens no diretório "imagens" usando um valor específico de limiar:

```bash
./main --lote -t 100
```

Treino da rede com rotulos_grupos.csv (gera modelo_rna.txt):

```bash
./main --treinar
```
