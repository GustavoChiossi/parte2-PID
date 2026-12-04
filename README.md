- Instalação das dependências (Ubuntu/Debian): sudo apt update sudo apt install g++ make pkg-config libopencv-dev

- Compilação (ajustar a versão de opencv4 caso necessário):
g++ -std=c++17 -O2 main.cpp -o main $(pkg-config --cflags --libs opencv4)

- Segunda opção de compilação:
g++ main.cpp -o main $(pkg-config --cflags opencv5) -lopencv_highgui -lopencv_imgcodecs -lopencv_core -lopencv_imgproc


- Uso:

Especificação do caminho da imagem (usa limiar 128):
./main
./main imagens/folha01.bmp

Análise da imagem usando um valor de limiar específico:
./main -t 100 imagens/folha01.bmp

Análise de todas as imagens presentes no diretório "imagens" (usa limiar 128)
./main --lote

Análise de todas as imagens no diretório "imagens" usando um valor específico de limiar
./main --lote -t 100

Treino da rede com rotulos_grupos.csv (gera modelo_rna.txt)
./main --treinar

Agrupamento das folhas para rotulagem
./main --agrupar

Geração do rotulos_grupos.csv a partir de saida/especies_grupos.csv preenchido 
./main --aplicar-grupos
