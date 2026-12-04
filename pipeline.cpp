// pipeline.cpp
// Base do projeto: estruturas de imagem e as etapas que levam da foto colorida até a lista
// de folhas encontradas (cinza -> limiarização -> morfologia -> componentes conexos -> fronteira).
#include <algorithm>
#include <cstdint>
#include <vector>

using namespace std;

// coordenada inteira de um pixel
struct Ponto {
    int x, y;
};

// imagem colorida: 3 bytes por pixel (R, G, B), guardados linha a linha
struct ImagemRGB {
    int largura = 0, altura = 0;
    vector<uint8_t> dados;

    // ponteiro para os 3 bytes do pixel (x, y)
    uint8_t* pixel(int x, int y) {
        return &dados[(y * largura + x) * 3];
    }
};

// imagem em tons de cinza: 1 byte por pixel
struct ImagemCinza {
    int largura, altura;
    vector<uint8_t> dados;
};

// imagem binária: 0 = fundo, 1 = folha
struct Binaria {
    int largura, altura;
    vector<uint8_t> dados;

    Binaria(int largura, int altura) : largura(largura), altura(altura), dados(largura * altura, 0) {}

    // verifica se (x, y) está dentro da imagem
    bool dentro(int x, int y) {
        return x >= 0 && y >= 0 && x < largura && y < altura;
    }

    // valor do pixel; 0 caso esteja fora da imagem
    int get(int x, int y) {
        return dentro(x, y) ? dados[y * largura + x] : 0;
    }

    // altera o valor de um pixel
    void set(int x, int y, int valor) {
        dados[y * largura + x] = valor;
    }
};

// elemento estruturante da morfologia: lista de deslocamentos em relação ao pixel central
struct ElementoEstruturante {
    vector<Ponto> pontos;
};

// uma folha detectada na imagem
struct Folha {
    vector<Ponto> fronteira;            // fronteira em ordem de percurso (seguidor de fronteira)
    vector<Ponto> contornoMorfologico;  // fronteira obtida pela morfologia (sem ordem)
    vector<Ponto> pixels;               // todos os pixels da folha (coordenadas da imagem original)
    int area;
};

// resultado da análise de uma imagem: limiar usado e folhas encontradas
struct ResultadoAnalise {
    int limiarUsado;
    vector<Folha> folhas;
};

// conversão de cada pixel RGB para grayscale
// somente 1 intensidade (média ponderada pela sensibilidade do olho a cada cor)
ImagemCinza transfGrayscale(ImagemRGB& imagem) {
    ImagemCinza imagemCinza;
    imagemCinza.largura = imagem.largura;
    imagemCinza.altura = imagem.altura;

    int quantidadePixels = imagem.largura * imagem.altura;
    imagemCinza.dados.resize(quantidadePixels);

    for (int indice = 0; indice < quantidadePixels; indice++) {
        imagemCinza.dados[indice] = (uint8_t)(0.299 * imagem.dados[3 * indice] + 0.587 * imagem.dados[3 * indice + 1] + 0.114 * imagem.dados[3 * indice + 2] + 0.5);
    }

    return imagemCinza;
}

// variante usada na parte 2: alem da intensidade, considera a saturacao (croma).
// pixels coloridos (ex.: parte verde-limao do coleus, que e clara) ficam escuros
// e passam a ser tratados como objeto; o fundo branco/cinza continua claro.
ImagemCinza transfGrayscaleCroma(ImagemRGB& imagem) {
    ImagemCinza imagemCinza = transfGrayscale(imagem);
    int quantidadePixels = imagem.largura * imagem.altura;

    for (int indice = 0; indice < quantidadePixels; indice++) {
        int r = imagem.dados[3 * indice];
        int g = imagem.dados[3 * indice + 1];
        int b = imagem.dados[3 * indice + 2];
        int croma = max(r, max(g, b)) - min(r, min(g, b));
        int valor = 255 - 2 * croma;
        if (valor < 0) {
            valor = 0;
        }
        // fica com o menor valor: intensidade ou croma (o que deixar o pixel mais escuro)
        if (valor < imagemCinza.dados[indice]) {
            imagemCinza.dados[indice] = (uint8_t)valor;
        }
    }

    return imagemCinza;
}

// limiar fixo
// separa objeto e fundo e usa as bordas para identificar a cor do fundo
Binaria limiarizar(ImagemCinza& imagem, int limiar) {
    int largura = imagem.largura;
    int altura = imagem.altura;
    int pixelsClarosBorda = 0;
    int quantidadePixelsBorda = 0;

    // contagem dos pixeis claros nas 4 bordas da imagem
    for (int x = 0; x < largura; x++) {
        quantidadePixelsBorda += 2;
        if (imagem.dados[x] > limiar) {
            pixelsClarosBorda++;
        }
        if (imagem.dados[(altura - 1) * largura + x] > limiar) {
            pixelsClarosBorda++;
        }
    }

    for (int y = 0; y < altura; y++) {
        quantidadePixelsBorda += 2;
        if (imagem.dados[y * largura] > limiar) {
            pixelsClarosBorda++;
        }
        if (imagem.dados[y * largura + largura - 1] > limiar) {
            pixelsClarosBorda++;
        }
    }

    // maioria dos pixels é clara, considera como sendo fundo
    int fundoClaro = (pixelsClarosBorda * 2 > quantidadePixelsBorda);

    Binaria imagemBinaria(largura, altura);

    // Gera a imagem binária, deixando as folhas representadas por pixels 1.
    for (int indice = 0; indice < (int)imagem.dados.size(); indice++) {
        int pixelAcimaDoLimiar = imagem.dados[indice] > limiar;
        imagemBinaria.dados[indice] = fundoClaro ? !pixelAcimaDoLimiar : pixelAcimaDoLimiar;
    }

    return imagemBinaria;
}

// conectividade 8
// quadrado com 9 posições
ElementoEstruturante quadrado3x3() {
    ElementoEstruturante elemento;

    for (int deslocamentoY = -1; deslocamentoY <= 1; deslocamentoY++) {
        for (int deslocamentoX = -1; deslocamentoX <= 1; deslocamentoX++) {
            elemento.pontos.push_back({deslocamentoX, deslocamentoY});
        }
    }

    return elemento;
}

// conectividade 4
// cruz 3x3
ElementoEstruturante cruz3x3() {
    ElementoEstruturante elemento;
    int coordenadas[5][2] = {{0, 0}, {-1, 0}, {1, 0}, {0, -1}, {0, 1}};

    for (int indice = 0; indice < 5; indice++) {
        elemento.pontos.push_back({coordenadas[indice][0], coordenadas[indice][1]});
    }

    return elemento;
}

// remoção dos pixels das bordas do objeto quando EE não cabe
// pixel = 1 somente se todos os pontos de EE caem sobre a folha
Binaria erosao(Binaria& imagem, ElementoEstruturante& elemento) {
    Binaria resultado(imagem.largura, imagem.altura);

    for (int y = 0; y < imagem.altura; y++) {
        for (int x = 0; x < imagem.largura; x++) {
            int elementoCabe = 1;

            for (int indice = 0; indice < (int)elemento.pontos.size(); indice++) {
                if (!imagem.get(x + elemento.pontos[indice].x, y + elemento.pontos[indice].y)) {
                    elementoCabe = 0;
                    break;
                }
            }

            if (elementoCabe) {
                resultado.set(x, y, 1);
            }
        }
    }

    return resultado;
}

// expande as regiões brancas quando algum ponto do elemento encontra o objeto
// pixel = 1 se algum ponto de EE cai sobre a folha
Binaria dilatacao(Binaria& imagem, ElementoEstruturante& elemento) {
    Binaria resultado(imagem.largura, imagem.altura);

    for (int y = 0; y < imagem.altura; y++) {
        for (int x = 0; x < imagem.largura; x++) {
            for (int indice = 0; indice < (int)elemento.pontos.size(); indice++) {
                if (imagem.get(x - elemento.pontos[indice].x, y - elemento.pontos[indice].y)) {
                    resultado.set(x, y, 1);
                    break;
                }
            }
        }
    }

    return resultado;
}

// abertura (erosão seguida de dilatação): remoção de pequenos ruídos
Binaria abertura(Binaria& imagem, ElementoEstruturante& elemento) {
    Binaria imagemTemporaria = erosao(imagem, elemento);
    return dilatacao(imagemTemporaria, elemento);
}

// fechamento (dilatação seguida de erosão): ajuste de pequenas falhas
Binaria fechamento(Binaria& imagem, ElementoEstruturante& elemento) {
    Binaria imagemTemporaria = dilatacao(imagem, elemento);
    return erosao(imagemTemporaria, elemento);
}

// adiciona uma margem preta para evitar que operações afetem as bordas diretamente
Binaria adicionarPad(Binaria& imagem, int margem) {
    Binaria resultado(imagem.largura + 2 * margem, imagem.altura + 2 * margem);

    for (int y = 0; y < imagem.altura; y++) {
        for (int x = 0; x < imagem.largura; x++) {
            resultado.set(x + margem, y + margem, imagem.get(x, y));
        }
    }

    return resultado;
}

// componentes conexos
// encontra todos os pixels de uma região conectada a partir de uma seed (busca em largura)
vector<int> componenteConectado(
    Binaria& imagem,
    int seed,
    ElementoEstruturante& elemento,
    vector<uint8_t>& visitado
) {
    vector<int> indicesComponente;

    if (!imagem.dados[seed] || visitado[seed]) {
        return indicesComponente;
    }

    int largura = imagem.largura;
    vector<int> frenteAtual;
    frenteAtual.push_back(seed);
    visitado[seed] = 1;

    // percorre os vizinhos em camadas
    // marca cada pixel para que não haja repetição
    while (frenteAtual.size() > 0) {
        for (int indice = 0; indice < (int)frenteAtual.size(); indice++) {
            indicesComponente.push_back(frenteAtual[indice]);
        }

        vector<int> proximaFrente;

        for (int indice = 0; indice < (int)frenteAtual.size(); indice++) {
            int indicePixel = frenteAtual[indice];
            int x = indicePixel % largura;
            int y = indicePixel / largura;

            for (int vizinho = 0; vizinho < (int)elemento.pontos.size(); vizinho++) {
                int proximoX = x + elemento.pontos[vizinho].x;
                int proximoY = y + elemento.pontos[vizinho].y;

                if (!imagem.dentro(proximoX, proximoY)) {
                    continue;
                }

                int indiceVizinho = proximoY * largura + proximoX;

                if (imagem.dados[indiceVizinho] && !visitado[indiceVizinho]) {
                    visitado[indiceVizinho] = 1;
                    proximaFrente.push_back(indiceVizinho);
                }
            }
        }

        frenteAtual = proximaFrente;
    }

    return indicesComponente;
}

// varre a imagem e realiza a conexão de componentes em cada folha ainda não visitada
// agrupa os pixels em componentes distintos
vector<vector<int>> rotularComponentes(Binaria& imagem, ElementoEstruturante& elemento) {
    vector<vector<int>> componentes;
    vector<uint8_t> visitado(imagem.dados.size(), 0);

    for (int indice = 0; indice < (int)imagem.dados.size(); indice++) {
        if (imagem.dados[indice] && !visitado[indice]) {
            componentes.push_back(
                componenteConectado(imagem, indice, elemento, visitado)
            );
        }
    }

    return componentes;
}

// preenchimento de regiões pretas internas que não estão conectadas ao fundo da imagem
// inverte a máscara e preenche a partir do pixel 0
// o que a cruz não pega vira 1
Binaria preencherBuracos(Binaria& imagem) {
    Binaria imagemComplementar(imagem.largura, imagem.altura);

    for (int indice = 0; indice < (int)imagem.dados.size(); indice++) {
        imagemComplementar.dados[indice] = !imagem.dados[indice];
    }

    vector<uint8_t> visitado(imagem.dados.size(), 0);
    ElementoEstruturante elemento = cruz3x3();

    // marcação do fundo alcançável a partir do primeiro pixel da imagem
    componenteConectado(imagemComplementar, 0, elemento, visitado);

    Binaria resultado(imagem.largura, imagem.altura);

    // não foi alcançado = objeto ou buraco
    for (int indice = 0; indice < (int)resultado.dados.size(); indice++) {
        resultado.dados[indice] = !visitado[indice];
    }

    return resultado;
}

// extração da borda
// subtrai a imagem erodida da imagem original
Binaria extrairContorno(Binaria& imagem, ElementoEstruturante& elemento) {
    Binaria imagemErodida = erosao(imagem, elemento);
    Binaria resultado(imagem.largura, imagem.altura);

    for (int indice = 0; indice < (int)imagem.dados.size(); indice++) {
        resultado.dados[indice] = imagem.dados[indice] && !imagemErodida.dados[indice];
    }

    return resultado;
}

// ordem dos vizinhos usada para percorrer os pixels da fronteira
// (sentido horário, começando pelo vizinho da esquerda)
Ponto VIZINHOS_8[8] = {{-1, 0}, {-1, -1}, {0, -1}, {1, -1}, {1, 0}, {1, 1}, {0, 1}, {-1, 1}};

// localiza o próximo pixel da fronteira seguindo a ordem circular dos vizinhos
// começa a busca logo depois do ponto anterior; devolve 0 se o pixel estiver isolado
int proximoPontoFronteira(
    Binaria& imagem,
    Ponto pontoBase,
    Ponto pontoAnterior,
    Ponto& proximoPonto,
    Ponto& novoPontoAnterior
) {
    int deslocamentoX = pontoAnterior.x - pontoBase.x;
    int deslocamentoY = pontoAnterior.y - pontoBase.y;
    int indiceInicial = -1;

    for (int indice = 0; indice < 8; indice++) {
        if (VIZINHOS_8[indice].x == deslocamentoX &&
            VIZINHOS_8[indice].y == deslocamentoY) {
            indiceInicial = indice;
        break;
            }
    }

    if (indiceInicial < 0) {
        return 0;
    }

    // procura o próximo pixel pertencente ao objeto ao redor do ponto atual
    for (int deslocamento = 1; deslocamento <= 8; deslocamento++) {
        int indiceVizinho = (indiceInicial + deslocamento) % 8;
        int indiceAnterior = (indiceVizinho + 7) % 8;

        proximoPonto = {pontoBase.x + VIZINHOS_8[indiceVizinho].x, pontoBase.y + VIZINHOS_8[indiceVizinho].y};

        if (imagem.get(proximoPonto.x, proximoPonto.y)) {
            novoPontoAnterior = {pontoBase.x + VIZINHOS_8[indiceAnterior].x, pontoBase.y + VIZINHOS_8[indiceAnterior].y};
            return 1;
        }
    }

    return 0;
}

// seguidor de fronteira: percorre a fronteira externa do objeto
// e devolve a sequencia de pontos encontrada
vector<Ponto> seguirFronteira(Binaria& imagem) {
    Ponto pontoInicial = {-1, -1};

    // achar o primeiro pixel branco
    // inicio no canto superior esquerdo
    for (int y = 0; y < imagem.altura && pontoInicial.x < 0; y++) {
        for (int x = 0; x < imagem.largura; x++) {
            if (imagem.get(x, y)) {
                pontoInicial = {x, y};
                break;
            }
        }
    }

    if (pontoInicial.x < 0) {
        return vector<Ponto>();
    }

    Ponto pontoAnteriorInicial = {pontoInicial.x - 1, pontoInicial.y};
    Ponto primeiroPonto, primeiroAnterior;

    if (!proximoPontoFronteira(imagem, pontoInicial, pontoAnteriorInicial, primeiroPonto, primeiroAnterior)) {
        return vector<Ponto>{pontoInicial};
    }

    vector<Ponto> fronteira;
    fronteira.push_back(pontoInicial);

    Ponto pontoAtual = primeiroPonto;
    Ponto pontoAnterior = primeiroAnterior;
    int limiteIteracoes = imagem.dados.size() * 8 + 16;

    // limite para evitar percurso infinito
    for (int iteracao = 0; iteracao < limiteIteracoes; iteracao++) {
        Ponto proximoPonto, novoPontoAnterior;

        if (!proximoPontoFronteira(imagem, pontoAtual, pontoAnterior, proximoPonto, novoPontoAnterior)) {
            break;
        }

        // Encerra quando o percurso retorna ao início na mesma direção.
        if (pontoAtual.x == pontoInicial.x && pontoAtual.y == pontoInicial.y && proximoPonto.x == primeiroPonto.x && proximoPonto.y == primeiroPonto.y) {
            break;
        }

        fronteira.push_back(pontoAtual);
        pontoAtual = proximoPonto;
        pontoAnterior = novoPontoAnterior;
    }

    return fronteira;
}

// função principal da segmentação: limpeza usando morfologia e extração das folhas
// usarCroma = true trata pixels coloridos claros (ex.: coleus) como folha
ResultadoAnalise analisarImagem(ImagemRGB& imagem, int limiar, bool usarCroma = false) {
    ResultadoAnalise resultado;
    resultado.limiarUsado = limiar;

    // tratamento da imagem
    ImagemCinza imagemCinza = usarCroma ? transfGrayscaleCroma(imagem) : transfGrayscale(imagem);
    Binaria imagemBinaria = limiarizar(imagemCinza, limiar);
    imagemBinaria = adicionarPad(imagemBinaria, 2);

    // limpeza da imagem
    ElementoEstruturante elemento = quadrado3x3();
    imagemBinaria = abertura(imagemBinaria, elemento);
    imagemBinaria = fechamento(imagemBinaria, elemento);
    imagemBinaria = preencherBuracos(imagemBinaria);

    // identifica regiões conectadas e descarta componentes muito pequenos (< 0,5% da imagem)
    vector<vector<int>> componentes = rotularComponentes(imagemBinaria, elemento);
    double areaMinima = 0.005 * imagem.largura * imagem.altura;

    for (int indiceComponente = 0; indiceComponente < (int)componentes.size(); indiceComponente++) {
        vector<int>& componente = componentes[indiceComponente];
        if ((double)componente.size() < areaMinima) {
            continue;
        }
        // reconstrução da imagem binária somente com o componente atual
        Binaria folhaBinaria(imagemBinaria.largura, imagemBinaria.altura);

        for (int indicePixel = 0; indicePixel < (int)componente.size(); indicePixel++) {
            folhaBinaria.dados[componente[indicePixel]] = 1;
        }

        Folha folhaDetectada;
        folhaDetectada.area = (int)componente.size();

        // pixels da folha na imagem original (desfaz a margem adicionada)
        for (int indicePixel = 0; indicePixel < (int)componente.size(); indicePixel++) {
            int x = componente[indicePixel] % imagemBinaria.largura - 2;
            int y = componente[indicePixel] / imagemBinaria.largura - 2;
            if (x >= 0 && y >= 0 && x < imagem.largura && y < imagem.altura) {
                folhaDetectada.pixels.push_back({x, y});
            }
        }
        // extração dos pixel do contorno
        Binaria contorno = extrairContorno(folhaBinaria, elemento);

        for (int y = 0; y < contorno.altura; y++) {
            for (int x = 0; x < contorno.largura; x++) {
                if (contorno.get(x, y)) {
                    // desfaz o deslocamento causado pela margem adicionada
                    folhaDetectada.contornoMorfologico.push_back({x - 2, y - 2});
                }
            }
        }

        // percorrimento do contorno para obter uma sequencia ordenada da fronteira
        vector<Ponto> pontosFronteira = seguirFronteira(contorno);
        for (int indicePonto = 0; indicePonto < (int)pontosFronteira.size(); indicePonto++) {
            folhaDetectada.fronteira.push_back({pontosFronteira[indicePonto].x - 2, pontosFronteira[indicePonto].y - 2});
        }

        resultado.folhas.push_back(folhaDetectada);
    }

    return resultado;
}
