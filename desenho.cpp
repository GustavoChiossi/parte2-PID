#include <string>
#include <vector>
#include <opencv2/imgproc.hpp>

using namespace std;
using namespace cv;

// converte a escala do projeto para o tamanho da fonte do opencv (cada unidade = 7 px de altura)
const double FATOR_TAMANHO_FONTE = 7.0 / 22.0;

// texto e posição do seu centro na imagem
struct Rotulo {
    string texto;
    int x, y;
};

// escreve o texto centrado em (centro_x, centro_y) sobre um fundo escurecido
void escreverTexto(ImagemRGB& imagem, const string& texto, int centro_x, int centro_y, int escala, const uint8_t cor[3]) {
    // usa os mesmos pixels da ImagemRGB, sem copiar
    Mat imagem_opencv(imagem.altura, imagem.largura, CV_8UC3, imagem.dados.data());

    double tamanho_fonte = escala * FATOR_TAMANHO_FONTE;
    int espessura = max(1, escala / 2);
    int margem = escala * 2;

    // mede o texto para centraliza-lo
    int linha_base = 0;
    Size tamanho_texto = getTextSize(texto, FONT_HERSHEY_SIMPLEX, tamanho_fonte, espessura, &linha_base);
    Point origem(centro_x - tamanho_texto.width / 2, centro_y + tamanho_texto.height / 2);

    // escurece o fundo do texto sem sair da imagem
    Rect fundo(origem.x - margem, origem.y - tamanho_texto.height - margem,
               tamanho_texto.width + 2 * margem, tamanho_texto.height + 2 * margem);
    fundo = fundo & Rect(0, 0, imagem_opencv.cols, imagem_opencv.rows);
    if (fundo.area() > 0) {
        imagem_opencv(fundo) /= 4;
    }

    putText(imagem_opencv, texto, origem, FONT_HERSHEY_SIMPLEX, tamanho_fonte, Scalar(cor[0], cor[1], cor[2]), espessura, LINE_AA);
}

// tamanho de letra proporcional ao tamanho da imagem, minimo 2
int escalaTexto(ImagemRGB& imagem) {
    int escala = imagem.largura / 400;
    if (escala < 2){
        return 2;
    } else {
        return escala;
    }
}

// escreve todos os rótulos em amarelo
void escreverRotulos(ImagemRGB& imagem, vector<Rotulo>& rotulos) {
    static const uint8_t amarelo[3] = {255, 235, 0};
    int escala = escalaTexto(imagem);
    for (int i = 0; i < (int)rotulos.size(); i++) {
        escreverTexto(imagem, rotulos[i].texto, rotulos[i].x, rotulos[i].y, escala, amarelo);
    }
}
