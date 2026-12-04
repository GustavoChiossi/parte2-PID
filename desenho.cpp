// desenho.cpp
// Desenho de texto direto na ImagemRGB (fonte 5x7 própria), para escrever o nome da espécie
// sobre cada folha sem depender de funções de desenho do OpenCV.
#include <string>
#include <vector>

using namespace std;

// texto a ser escrito sobre a imagem
struct Rotulo {
    string texto;     // maiúsculas, dígitos e espaço
    int x, y;         // centro do texto, em pixels da imagem
};

// desenho de cada caractere: 35 posições = 7 linhas de 5 colunas, lidas da esquerda
// para a direita e de cima para baixo ('#' = pixel aceso, '.' = apagado)
static const char* glifo(char c) {
    switch (c) {
        case 'A': return ".###.#...##...#######...##...##...#";
        case 'C': return ".###.#...##....#....#....#...#.###.";
        case 'D': return "####.#...##...##...##...##...#####.";
        case 'E': return "######....#....####.#....#....#####";
        case 'F': return "######....#....####.#....#....#....";
        case 'G': return ".###.#...##....#.####...##...#.###.";
        case 'H': return "#...##...##...#######...##...##...#";
        case 'I': return ".###...#....#....#....#....#...###.";
        case 'L': return "#....#....#....#....#....#....#####";
        case 'M': return "#...###.###.#.##.#.##...##...##...#";
        case 'O': return ".###.#...##...##...##...##...#.###.";
        case 'P': return "####.#...##...#####.#....#....#....";
        case 'Q': return ".###.#...##...##...##.#.##..#..##.#";
        case 'R': return "####.#...##...#####.#.#..#..#.#...#";
        case 'S': return ".#####....#.....###.....#....#####.";
        case 'T': return "#####..#....#....#....#....#....#..";
        case 'U': return "#...##...##...##...##...##...#.###.";
        case 'V': return "#...##...##...##...##...#.#.#...#..";
        case '0': return ".###.#...##..###.#.###..##...#.###.";
        case '1': return "..#...##....#....#....#....#...###.";
        case '2': return ".###.#...#....#...#...#...#...#####";
        case '3': return "####.....#....#.###.....#....#####.";
        case '4': return "...#...##..#.#.#..#.#####...#....#.";
        case '5': return "######....####.....#....##...#.###.";
        case '6': return ".###.#....#....####.#...##...#.###.";
        case '7': return "#####....#...#...#...#....#....#...";
        case '8': return ".###.#...##...#.###.#...##...#.###.";
        case '9': return ".###.#...##...#.####....#....#.###.";
        default: return nullptr;  // espaço e caracteres desconhecidos
    }
}

// escreve o texto centrado em (cx, cy) sobre um retângulo escuro
// escala = tamanho de cada "pixel" da fonte; cada caractere ocupa 6 colunas (5 + 1 de espaço)
void escreverTexto(ImagemRGB& imagem, const string& texto, int cx, int cy, int escala, const uint8_t cor[3]) {
    int larguraTexto = (int)texto.size() * 6 * escala - escala;
    int alturaTexto = 7 * escala;
    int x0 = cx - larguraTexto / 2;
    int y0 = cy - alturaTexto / 2;
    int margem = escala * 2;

    // escurece o fundo do texto (divide cada canal por 4) para dar contraste
    for (int y = y0 - margem; y < y0 + alturaTexto + margem; y++) {
        for (int x = x0 - margem; x < x0 + larguraTexto + margem; x++) {
            if (x < 0 || y < 0 || x >= imagem.largura || y >= imagem.altura) {
                continue;
            }
            uint8_t* p = imagem.pixel(x, y);
            p[0] = p[0] / 4;
            p[1] = p[1] / 4;
            p[2] = p[2] / 4;
        }
    }

    // pinta cada pixel aceso do glifo como um quadrado escala x escala
    for (int i = 0; i < (int)texto.size(); i++) {
        const char* g = glifo(texto[i]);
        if (!g) {
            continue;
        }
        for (int linha = 0; linha < 7; linha++) {
            for (int col = 0; col < 5; col++) {
                if (g[linha * 5 + col] != '#') {
                    continue;
                }
                for (int dy = 0; dy < escala; dy++) {
                    for (int dx = 0; dx < escala; dx++) {
                        int x = x0 + i * 6 * escala + col * escala + dx;
                        int y = y0 + linha * escala + dy;
                        if (x < 0 || y < 0 || x >= imagem.largura || y >= imagem.altura) {
                            continue;
                        }
                        uint8_t* p = imagem.pixel(x, y);
                        p[0] = cor[0];
                        p[1] = cor[1];
                        p[2] = cor[2];
                    }
                }
            }
        }
    }
}

// tamanho de letra proporcional à imagem (mínimo 2)
int escalaTexto(ImagemRGB& imagem) {
    int e = imagem.largura / 400;
    return e < 2 ? 2 : e;
}

// escreve todos os rótulos em amarelo
void escreverRotulos(ImagemRGB& imagem, vector<Rotulo>& rotulos) {
    static const uint8_t amarelo[3] = {255, 235, 0};
    int escala = escalaTexto(imagem);
    for (int i = 0; i < (int)rotulos.size(); i++) {
        escreverTexto(imagem, rotulos[i].texto, rotulos[i].x, rotulos[i].y, escala, amarelo);
    }
}
