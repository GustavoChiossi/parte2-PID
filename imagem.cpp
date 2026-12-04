// imagem.cpp
// Única parte que usa o OpenCV: abrir, exibir e salvar imagens. Internamente o projeto
// trabalha com ImagemRGB (ordem R, G, B); o OpenCV usa a ordem B, G, R.
#include <string>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/highgui.hpp>

using namespace std;
using namespace cv;

// titulo da janela atual aberta, usa para avançar as folhas
string janelaAtual;

// abertura da imagem
// copia seus pixels para ImagemRGB
bool abrirImagem(string caminho, ImagemRGB& imagemSaida) {
    Mat imagemBGR = imread(caminho, IMREAD_COLOR);

    if (imagemBGR.empty()) {
        return false;
    }

    imagemSaida.largura = imagemBGR.cols;
    imagemSaida.altura = imagemBGR.rows;
    imagemSaida.dados.resize(imagemBGR.cols * imagemBGR.rows * 3);

    // inversão da ordem dos canais para RGB
    for (int y = 0; y < imagemBGR.rows; y++) {
        uint8_t* pixelsOrigem = imagemBGR.ptr(y);
        for (int x = 0; x < imagemBGR.cols; x++) {
            uint8_t* pixelDestino = imagemSaida.pixel(x, y);
            pixelDestino[0] = pixelsOrigem[3 * x + 2]; // r
            pixelDestino[1] = pixelsOrigem[3 * x + 1]; // g
            pixelDestino[2] = pixelsOrigem[3 * x + 0]; // b
        }
    }

    return true;
}

// pinta de vermelho os pixels que pertencem na fronteira obtida
void pintarFronteira(ImagemRGB& imagem, vector<Ponto>& fronteira) {
    for (int indicePonto = 0; indicePonto < (int)fronteira.size(); indicePonto++) {
        int x = fronteira[indicePonto].x;
        int y = fronteira[indicePonto].y;

        // ignora pontos fora dos limites da imagem
        if (x < 0 || y < 0 || x >= imagem.largura || y >= imagem.altura) {
            continue;
        }

        uint8_t* pixel = imagem.pixel(x, y);
        pixel[0] = 255;
        pixel[1] = 0;
        pixel[2] = 0;
    }
}

// redimensionamento da imagem para exibição
// maior dimensão limitada a 900 pixels
Mat montarParaExibicao(ImagemRGB& imagem) {
    int maiorDimensao = MAX(imagem.largura, imagem.altura);
    int fatorReducao = MAX(1, (maiorDimensao + 899) / 900);
    int larguraReduzida = (imagem.largura + fatorReducao - 1) / fatorReducao;
    int alturaReduzida = (imagem.altura + fatorReducao - 1) / fatorReducao;

    Mat imagemBGR(alturaReduzida, larguraReduzida, CV_8UC3);

    for (int y = 0; y < alturaReduzida; y++) {
        uint8_t* linhaDestino = imagemBGR.ptr(y);
        for (int x = 0; x < larguraReduzida; x++) {
            // seleção de um pixel para representação da região original correspondente
            int origemX = MIN(x * fatorReducao + fatorReducao / 2, imagem.largura - 1);
            int origemY = MIN(y * fatorReducao + fatorReducao / 2, imagem.altura - 1);
            uint8_t* pixelOrigem = imagem.pixel(origemX, origemY);

            uint8_t vermelho = pixelOrigem[0];
            uint8_t verde = pixelOrigem[1];
            uint8_t azul = pixelOrigem[2];

            // garantia que a linha vermelha não vai desaparecer após a redução
            if (fatorReducao > 1) {
                bool encontrouFronteira = false;
                for (int yBloco = y * fatorReducao; yBloco < MIN((y + 1) * fatorReducao, imagem.altura) && !encontrouFronteira; yBloco++) {
                    for (int xBloco = x * fatorReducao; xBloco < MIN((x + 1) * fatorReducao, imagem.largura); xBloco++) {
                        uint8_t* pixelBloco = imagem.pixel(xBloco, yBloco);
                        if (pixelBloco[0] == 255 && pixelBloco[1] == 0 && pixelBloco[2] == 0) {
                            vermelho = 255;
                            verde = 0;
                            azul = 0;
                            encontrouFronteira = true;
                            break;
                        }
                    }
                }
            }

            // inversão dos canais de RGB para BGR
            linhaDestino[3 * x + 0] = azul;
            linhaDestino[3 * x + 1] = verde;
            linhaDestino[3 * x + 2] = vermelho;
        }
    }

    return imagemBGR;
}

// mostragem da imagem, Enter para avançar, Esc para parar a sequencia
bool exibir(ImagemRGB& imagem, string& titulo) {
    Mat imagemBGR = montarParaExibicao(imagem);

    // fecha a janela anterior quando o título muda
    if (janelaAtual != "" && janelaAtual != titulo) {
        destroyWindow(janelaAtual);
    }

    janelaAtual = titulo;
    imshow(titulo, imagemBGR);

    // espera uma tecla: 13/10 = Enter, 27 = Esc (outras teclas são ignoradas)
    while (true) {
        int tecla = waitKey(0);
        if (tecla == 13 || tecla == 10) {
            return true;
        }
        if (tecla == 27) {
            return false;
        }
    }
}

// fechamento de todas as janelas + limpeza do titulo
void fecharJanelas() {
    destroyAllWindows();
    janelaAtual = "";
}

// conversão dos canais para BGR e gravação do arquivo em "saida"
bool salvarImagem(string caminho, ImagemRGB& imagem) {
    Mat imagemBGR(imagem.altura, imagem.largura, CV_8UC3);

    for (int y = 0; y < imagem.altura; y++) {
        uint8_t* linhaDestino = imagemBGR.ptr(y);
        for (int x = 0; x < imagem.largura; x++) {
            uint8_t* pixelOrigem = imagem.pixel(x, y);
            linhaDestino[3 * x + 0] = pixelOrigem[2];
            linhaDestino[3 * x + 1] = pixelOrigem[1];
            linhaDestino[3 * x + 2] = pixelOrigem[0];
        }
    }

    return imwrite(caminho, imagemBGR);
}
