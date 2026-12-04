// desenho.cpp
// Escreve textos sobre a ImagemRGB (número e nome da espécie sobre cada folha, etiquetas das
// miniaturas do agrupamento) usando a função putText do OpenCV.
#include <string>
#include <vector>
#include <opencv2/imgproc.hpp>

using namespace std;
using namespace cv;

// a fonte do OpenCV com tamanho 1.0 tem cerca de 22 px de altura; com este fator, cada
// unidade de "escala" equivale a 7 px de altura de letra
const double FATOR_TAMANHO_FONTE = 7.0 / 22.0;

// texto a ser escrito sobre a imagem
struct Rotulo {
    string texto;     // número + nome da espécie
    int x, y;         // centro do texto, em pixels da imagem
};

// escreve o texto centrado em (centro_x, centro_y) sobre um retângulo escurecido
// escala = tamanho da letra (cada unidade = 7 px de altura)
void escreverTexto(ImagemRGB& imagem, const string& texto, int centro_x, int centro_y, int escala, const uint8_t cor[3]) {
    // Mat que aponta para os mesmos bytes da ImagemRGB (não copia nada), então o que o OpenCV
    // desenhar nele já fica na imagem. A cor é gravada canal a canal, então R, G, B continua valendo.
    Mat imagem_opencv(imagem.altura, imagem.largura, CV_8UC3, imagem.dados.data());

    double tamanho_fonte = escala * FATOR_TAMANHO_FONTE;
    int espessura = max(1, escala / 2);
    int margem = escala * 2;

    // tamanho que o texto vai ocupar, para poder centralizá-lo
    int linha_base = 0;
    Size tamanho_texto = getTextSize(texto, FONT_HERSHEY_SIMPLEX, tamanho_fonte, espessura, &linha_base);
    // putText recebe o canto inferior esquerdo do texto
    Point origem(centro_x - tamanho_texto.width / 2, centro_y + tamanho_texto.height / 2);

    // escurece o fundo do texto (divide cada canal por 4) para dar contraste;
    // a interseção com o retângulo da imagem evita sair dos limites
    // (a linha de base não entra na altura, pois maiúsculas e dígitos não descem abaixo dela)
    Rect fundo(origem.x - margem, origem.y - tamanho_texto.height - margem,
               tamanho_texto.width + 2 * margem, tamanho_texto.height + 2 * margem);
    fundo = fundo & Rect(0, 0, imagem_opencv.cols, imagem_opencv.rows);
    if (fundo.area() > 0) {
        imagem_opencv(fundo) /= 4;
    }

    putText(imagem_opencv, texto, origem, FONT_HERSHEY_SIMPLEX, tamanho_fonte, Scalar(cor[0], cor[1], cor[2]), espessura, LINE_AA);
}

// tamanho de letra proporcional à imagem (mínimo 2)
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
