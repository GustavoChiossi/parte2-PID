// descritores.cpp
// Calcula os 25 descritores de cada folha (16 de forma e 9 de cor), usados pela rede neural e pelo agrupamento.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

using namespace std;

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// número de faixas do perfil e total de descritores
const int NB_PERFIL = 10;
const int N_DESC = 6 + NB_PERFIL + 9;

// nome de cada descritor, na ordem do vetor
const char* NOMES_DESC[N_DESC] = {
    "aspecto", "extensao", "solidez", "circularidade", "rugosidade", "assimetria",
    "perfil0", "perfil1", "perfil2", "perfil3", "perfil4",
    "perfil5", "perfil6", "perfil7", "perfil8", "perfil9",
    "R", "G", "B", "contraste", "fracVermelho", "fracLima", "brilho", "brilhoP95", "textura"
};

// posição de cada descritor no vetor, ordem importa
enum Descritor {
    D_ASPECTO = 0,
    D_EXTENSAO,
    D_SOLIDEZ,
    D_CIRCULARIDADE,
    D_RUGOSIDADE,
    D_ASSIMETRIA,
    D_PERFIL,  // 10 posições do perfil
    D_COR_R = D_PERFIL + NB_PERFIL,
    D_COR_G,
    D_COR_B,
    D_CONTRASTE,
    D_FRAC_VERMELHO,
    D_FRAC_LIMA,
    D_BRILHO,
    D_BRILHO_P95,
    D_TEXTURA
};

// confere na compilação se o enum e N_DESC batem
static_assert(D_TEXTURA + 1 == N_DESC, "N_DESC não bate com o enum Descritor");

// limites e parâmetros
const int MIN_PIXELS_FOLHA = 10; // abaixo disso a folha é ignorada
const int MIN_PIXELS_INTERIOR = 20; // abaixo disso usa a folha toda
const int DIVISOR_RAIO_INTERIOR = 50; // raio da erosão = comprimento / 50
const int RAIO_INTERIOR_MIN = 2;
const int DIVISOR_PASSO_TEXTURA = 100; // passo do gradiente = comprimento / 100
const double SATURACAO_MIN = 0.35;
const double MATIZ_VERMELHO_MAX = 20;
const double MATIZ_VERMELHO_MIN = 340;
const double MATIZ_LIMA_MIN = 55;
const double MATIZ_LIMA_MAX = 95;
const double VALOR_LIMA_MIN = 0.55;
const double LIMIAR_BRILHO = 0.15;
const double PERCENTIL_BRILHO = 0.95;

// cor do fundo da foto
struct CorFundo {
    double vermelho = 255, verde = 255, azul = 255;
};

// ponto com coordenadas reais
struct PontoD {
    double x, y;
};

// cor de um pixel (0..1)
struct CorPixel {
    float vermelho = 0, verde = 0, azul = 0;
};

// folha alinhada pelos seus eixos
struct Alinhamento {
    int x_minimo = 0, x_maximo = 0, y_minimo = 0, y_maximo = 0;  // caixa envolvente
    vector<double> coordenada_u, coordenada_v; // posição de cada pixel nos eixos maior (u) e menor (v)
    double u_minimo = 0, u_medio = 0;
    double comprimento = 1, largura = 1;
};

// mediana de um vetor
static double medianaDe(vector<double>& valores) {
    if (valores.empty()) {
        return 0;
    }
    size_t meio = valores.size() / 2;
    nth_element(valores.begin(), valores.begin() + meio, valores.end());
    return valores[meio];
}

// estima a cor do fundo pela mediana dos pixels fora das folhas
CorFundo estimarFundo(ImagemRGB& imagem, vector<Folha>& folhas) {
    vector<uint8_t> ocupado(imagem.largura * imagem.altura, 0);

    // marca os pixels das folhas
    for (int i = 0; i < (int)folhas.size(); i++) {
        for (int j = 0; j < (int)folhas[i].pixels.size(); j++) {
            ocupado[folhas[i].pixels[j].y * imagem.largura + folhas[i].pixels[j].x] = 1;
        }
    }

    vector<double> vermelhos, verdes, azuis;
    for (int y = 0; y < imagem.altura; y += 5) {
        for (int x = 0; x < imagem.largura; x += 5) {
            if (ocupado[y * imagem.largura + x]) {
                continue;
            }
            uint8_t* pixel = imagem.pixel(x, y);
            vermelhos.push_back(pixel[0]);
            verdes.push_back(pixel[1]);
            azuis.push_back(pixel[2]);
        }
    }

    // mínimo 1 para não dividir por zero
    CorFundo fundo;
    if (!vermelhos.empty()) {
        fundo.vermelho = max(1.0, medianaDe(vermelhos));
        fundo.verde = max(1.0, medianaDe(verdes));
        fundo.azul = max(1.0, medianaDe(azuis));
    }
    return fundo;
}

// produto vetorial, positivo quando o giro é anti-horário
static double produtoVetorial(PontoD origem, PontoD ponto_a, PontoD ponto_b) {
    return (ponto_a.x - origem.x) * (ponto_b.y - origem.y) - (ponto_a.y - origem.y) * (ponto_b.x - origem.x);
}

// área e perímetro do fecho convexo (menor polígono convexo que envolve a folha)
static void fechoConvexo(vector<Ponto>& pontos, double& area, double& perimetro) {
    vector<PontoD> ordenados;
    for (int i = 0; i < (int)pontos.size(); i++) {
        ordenados.push_back({(double)pontos[i].x, (double)pontos[i].y});
    }
    // ordena e remove pontos repetidos
    sort(ordenados.begin(), ordenados.end(), [](const PontoD& primeiro, const PontoD& segundo) {
        return primeiro.x < segundo.x || (primeiro.x == segundo.x && primeiro.y < segundo.y);
    });
    ordenados.erase(unique(ordenados.begin(), ordenados.end(), [](const PontoD& primeiro, const PontoD& segundo) {
        return primeiro.x == segundo.x && primeiro.y == segundo.y;
    }), ordenados.end());

    area = 0;
    perimetro = 0;
    int quantidade = (int)ordenados.size();
    if (quantidade < 3) {
        return;
    }

    vector<PontoD> fecho(2 * quantidade);
    int tamanho_fecho = 0;
    // primeira metade do fecho
    for (int i = 0; i < quantidade; i++) {
        while (tamanho_fecho >= 2 && produtoVetorial(fecho[tamanho_fecho - 2], fecho[tamanho_fecho - 1], ordenados[i]) <= 0) {
            tamanho_fecho--;
        }
        fecho[tamanho_fecho++] = ordenados[i];
    }
    // segunda metade do fecho
    for (int i = quantidade - 2, tamanho_minimo = tamanho_fecho + 1; i >= 0; i--) {
        while (tamanho_fecho >= tamanho_minimo && produtoVetorial(fecho[tamanho_fecho - 2], fecho[tamanho_fecho - 1], ordenados[i]) <= 0) {
            tamanho_fecho--;
        }
        fecho[tamanho_fecho++] = ordenados[i];
    }
    tamanho_fecho--;  // o último ponto repete o primeiro

    // área e perímetro do polígono
    for (int i = 0; i < tamanho_fecho; i++) {
        PontoD atual = fecho[i], proximo = fecho[(i + 1) % tamanho_fecho];
        area += atual.x * proximo.y - proximo.x * atual.y;
        perimetro += sqrt((proximo.x - atual.x) * (proximo.x - atual.x) + (proximo.y - atual.y) * (proximo.y - atual.y));
    }
    area = fabs(area) / 2;
}

// converte RGB para HSV (matiz em graus)
static void rgbParaHsv(double vermelho, double verde, double azul, double& matiz, double& saturacao, double& valor) {
    double maior = max(vermelho, max(verde, azul));
    double menor = min(vermelho, min(verde, azul));
    double delta = maior - menor;

    valor = maior;
    if (maior > 1e-9) {
        saturacao = delta / maior;
    } else {
        saturacao = 0;
    }

    if (delta < 1e-9) {
        matiz = 0;
    } else if (maior == vermelho) {
        matiz = 60 * fmod((verde - azul) / delta + 6, 6);
    } else if (maior == verde) {
        matiz = 60 * ((azul - vermelho) / delta + 2);
    } else {
        matiz = 60 * ((vermelho - verde) / delta + 4);
    }
}

// gira a folha para alinhar o eixo maior, com o lado mais fino sempre em u positivo
static Alinhamento alinharFolha(vector<Ponto>& pixels) {
    Alinhamento alinhamento;
    int quantidade = (int)pixels.size();

    // centro e caixa envolvente
    double centro_x = 0;
    double centro_y = 0;
    alinhamento.x_minimo = pixels[0].x;
    alinhamento.x_maximo = pixels[0].x;
    alinhamento.y_minimo = pixels[0].y;
    alinhamento.y_maximo = pixels[0].y;
    for (int i = 0; i < quantidade; i++) {
        centro_x += pixels[i].x;
        centro_y += pixels[i].y;
        alinhamento.x_minimo = min(alinhamento.x_minimo, pixels[i].x);
        alinhamento.x_maximo = max(alinhamento.x_maximo, pixels[i].x);
        alinhamento.y_minimo = min(alinhamento.y_minimo, pixels[i].y);
        alinhamento.y_maximo = max(alinhamento.y_maximo, pixels[i].y);
    }
    centro_x /= quantidade;
    centro_y /= quantidade;

    // ângulo do eixo principal
    double momento_xx = 0;
    double momento_yy = 0;
    double momento_xy = 0;
    for (int i = 0; i < quantidade; i++) {
        double deslocamento_x = pixels[i].x - centro_x;
        double deslocamento_y = pixels[i].y - centro_y;
        momento_xx += deslocamento_x * deslocamento_x;
        momento_yy += deslocamento_y * deslocamento_y;
        momento_xy += deslocamento_x * deslocamento_y;
    }
    double angulo = 0.5 * atan2(2 * momento_xy, momento_xx - momento_yy);
    double cosseno = cos(angulo);
    double seno = sin(angulo);

    // projeta cada pixel nos eixos u e v
    alinhamento.coordenada_u.resize(quantidade);
    alinhamento.coordenada_v.resize(quantidade);
    double u_medio = 0;
    for (int i = 0; i < quantidade; i++) {
        double deslocamento_x = pixels[i].x - centro_x;
        double deslocamento_y = pixels[i].y - centro_y;
        alinhamento.coordenada_u[i] = deslocamento_x * cosseno + deslocamento_y * seno;
        alinhamento.coordenada_v[i] = -deslocamento_x * seno + deslocamento_y * cosseno;
        u_medio += alinhamento.coordenada_u[i];
    }
    u_medio /= quantidade;

    // deixa o lado mais fino sempre em u positivo
    double terceiro_momento = 0;
    for (int i = 0; i < quantidade; i++) {
        double diferenca_u = alinhamento.coordenada_u[i] - u_medio;
        terceiro_momento += diferenca_u * diferenca_u * diferenca_u;
    }
    if (terceiro_momento < 0) {
        for (int i = 0; i < quantidade; i++) {
            alinhamento.coordenada_u[i] = -alinhamento.coordenada_u[i];
        }
        u_medio = -u_medio;
    }

    // comprimento e largura da folha
    double u_minimo = 1e18;
    double u_maximo = -1e18;
    double v_minimo = 1e18;
    double v_maximo = -1e18;
    for (int i = 0; i < quantidade; i++) {
        u_minimo = min(u_minimo, alinhamento.coordenada_u[i]);
        u_maximo = max(u_maximo, alinhamento.coordenada_u[i]);
        v_minimo = min(v_minimo, alinhamento.coordenada_v[i]);
        v_maximo = max(v_maximo, alinhamento.coordenada_v[i]);
    }

    alinhamento.u_minimo = u_minimo;
    alinhamento.u_medio = u_medio;
    alinhamento.comprimento = u_maximo - u_minimo + 1;
    alinhamento.largura = v_maximo - v_minimo + 1;
    return alinhamento;
}

// descritores de forma (posições 0 a 15)
static void descritoresForma(vector<double>& descritor, Folha& folha, Alinhamento& alinhamento) {
    int quantidade_pixels = (int)folha.pixels.size();
    double comprimento = alinhamento.comprimento;
    double largura = alinhamento.largura;
    double area = quantidade_pixels;

    // aspecto, largura / comprimento
    descritor[D_ASPECTO] = largura / comprimento;
    // extensão, quanto da caixa a folha ocupa
    descritor[D_EXTENSAO] = area / (comprimento * largura);

    // solidez, área da folha / área do fecho convexo
    double area_fecho;
    double perimetro_fecho;
    fechoConvexo(folha.contornoMorfologico, area_fecho, perimetro_fecho);
    area_fecho += perimetro_fecho / 2 + 1;  // corrige a área do fecho
    descritor[D_SOLIDEZ] = min(1.0, area / area_fecho);

    // circularidade (1 = círculo)
    double pixels_borda = (double)folha.contornoMorfologico.size();
    descritor[D_CIRCULARIDADE] = 4 * M_PI * area / (pixels_borda * pixels_borda);

    // rugosidade, bordas serrilhadas aumentam o valor
    if (perimetro_fecho > 0) {
        descritor[D_RUGOSIDADE] = pixels_borda / perimetro_fecho;
    } else {
        descritor[D_RUGOSIDADE] = 1;
    }

    // assimetria, posição do centro de massa (0..1)
    descritor[D_ASSIMETRIA] = (alinhamento.u_medio - alinhamento.u_minimo) / comprimento;

    // perfil, quantidade de pixels em cada faixa do comprimento
    vector<double> perfil(NB_PERFIL, 0.0);
    for (int i = 0; i < quantidade_pixels; i++) {
        int faixa = (int)((alinhamento.coordenada_u[i] - alinhamento.u_minimo) / comprimento * NB_PERFIL);
        if (faixa >= NB_PERFIL) {
            faixa = NB_PERFIL - 1;
        }
        perfil[faixa]++;
    }
    // largura média de cada faixa, proporcional ao comprimento
    for (int k = 0; k < NB_PERFIL; k++) {
        descritor[D_PERFIL + k] = perfil[k] / (comprimento / NB_PERFIL) / comprimento;
    }
}

// máscara da folha
static vector<uint8_t> mascaraDaFolha(vector<Ponto>& pixels, Alinhamento& alinhamento, int largura, int altura) {
    vector<uint8_t> mascara(largura * altura, 0);
    for (int i = 0; i < (int)pixels.size(); i++) {
        mascara[(pixels[i].y - alinhamento.y_minimo) * largura + (pixels[i].x - alinhamento.x_minimo)] = 1;
    }
    return mascara;
}

// interior da folha (sem a borda), usando somas acumuladas
static vector<uint8_t> mascaraInterior(vector<uint8_t>& mascara, int largura, int altura, int raio) {
    // soma acumulada da máscara
    int largura_soma = largura + 1;
    vector<int> soma(largura_soma * (altura + 1), 0);
    for (int y = 0; y < altura; y++) {
        for (int x = 0; x < largura; x++) {
            soma[(y + 1) * largura_soma + x + 1] = mascara[y * largura + x] + soma[y * largura_soma + x + 1] + soma[(y + 1) * largura_soma + x] - soma[y * largura_soma + x];
        }
    }

    int janela = (2 * raio + 1) * (2 * raio + 1);
    vector<uint8_t> interior(largura * altura, 0);
    for (int y = raio; y < altura - raio; y++) {
        for (int x = raio; x < largura - raio; x++) {
            int total = soma[(y + raio + 1) * largura_soma + x + raio + 1] - soma[(y - raio) * largura_soma + x + raio + 1] - soma[(y + raio + 1) * largura_soma + x - raio] + soma[(y - raio) * largura_soma + x - raio];
            interior[y * largura + x] = (total == janela);
        }
    }
    return interior;
}

// pixel vermelho (manchas do coleus)
static bool ehVermelho(double matiz, double saturacao) {
    return saturacao > SATURACAO_MIN && (matiz < MATIZ_VERMELHO_MAX || matiz > MATIZ_VERMELHO_MIN);
}

// pixel verde-limão
static bool ehLima(double matiz, double saturacao, double valor) {
    return saturacao > SATURACAO_MIN && matiz > MATIZ_LIMA_MIN && matiz < MATIZ_LIMA_MAX && valor > VALOR_LIMA_MIN;
}

// descritores de cor (posições 16 a 23)
static void descritoresCor(vector<double>& descritor, vector<CorPixel>& cores, vector<float>& cinza, vector<uint8_t>& mascara) {
    vector<double> cinzas;
    double soma_vermelho = 0;
    double soma_verde = 0;
    double soma_azul = 0;
    int quantidade_pixels = 0;
    int quantidade_vermelho = 0;
    int quantidade_lima = 0;

    // soma as cores e conta os pixels vermelhos e lima
    for (int i = 0; i < (int)mascara.size(); i++) {
        if (!mascara[i]) {
            continue;
        }
        quantidade_pixels++;
        soma_vermelho += cores[i].vermelho;
        soma_verde += cores[i].verde;
        soma_azul += cores[i].azul;
        cinzas.push_back(cinza[i]);

        double matiz, saturacao, valor;
        rgbParaHsv(cores[i].vermelho, cores[i].verde, cores[i].azul, matiz, saturacao, valor);
        if (ehVermelho(matiz, saturacao)) {
            quantidade_vermelho++;
        }
        if (ehLima(matiz, saturacao, valor)) {
            quantidade_lima++;
        }
    }
    if (quantidade_pixels == 0) {
        return;
    }

    descritor[D_COR_R] = soma_vermelho / quantidade_pixels;
    descritor[D_COR_G] = soma_verde / quantidade_pixels;
    descritor[D_COR_B] = soma_azul / quantidade_pixels;

    // contraste = desvio padrão do cinza
    double media = 0;
    for (int i = 0; i < (int)cinzas.size(); i++) {
        media += cinzas[i];
    }
    media /= cinzas.size();
    double variancia = 0;
    for (int i = 0; i < (int)cinzas.size(); i++) {
        variancia += (cinzas[i] - media) * (cinzas[i] - media);
    }
    descritor[D_CONTRASTE] = sqrt(variancia / cinzas.size());
    descritor[D_FRAC_VERMELHO] = (double)quantidade_vermelho / quantidade_pixels;
    descritor[D_FRAC_LIMA] = (double)quantidade_lima / quantidade_pixels;

    // brilho, folhas lustrosas (araçá) têm manchas mais claras
    vector<double> copia = cinzas;
    double mediana = medianaDe(copia);
    int quantidade_brilho = 0;
    for (int i = 0; i < (int)cinzas.size(); i++) {
        if (cinzas[i] > mediana + LIMIAR_BRILHO) {
            quantidade_brilho++;
        }
    }
    descritor[D_BRILHO] = (double)quantidade_brilho / quantidade_pixels;
    // percentil 95 do cinza em relação à mediana
    size_t posicao_percentil = (size_t)(cinzas.size() * PERCENTIL_BRILHO);
    nth_element(cinzas.begin(), cinzas.begin() + posicao_percentil, cinzas.end());
    descritor[D_BRILHO_P95] = cinzas[posicao_percentil] - mediana;
}

// textura (posição 24), variação média do cinza entre pixels vizinhos
static double calcularTextura(vector<float>& cinza, vector<uint8_t>& mascara, int largura, int altura, double comprimento) {
    int passo = max(1, (int)(comprimento / DIVISOR_PASSO_TEXTURA));
    double soma_gradientes = 0;
    int quantidade_gradientes = 0;
    for (int y = 0; y + passo < altura; y++) {
        for (int x = 0; x + passo < largura; x++) {
            int indice = y * largura + x;
            // só usa pixels dentro da máscara
            if (!mascara[indice] || !mascara[indice + passo] || !mascara[indice + passo * largura]) {
                continue;
            }
            soma_gradientes += fabs(cinza[indice + passo] - cinza[indice]) + fabs(cinza[indice + passo * largura] - cinza[indice]);
            quantidade_gradientes++;
        }
    }
    if (quantidade_gradientes == 0) {
        return 0;
    }
    return soma_gradientes / quantidade_gradientes;
}

// calcula os 25 descritores de uma folha
vector<double> calcularDescritores(ImagemRGB& imagem, Folha& folha, CorFundo& fundo) {
    vector<double> descritor(N_DESC, 0.0);
    vector<Ponto>& pixels = folha.pixels;
    if ((int)pixels.size() < MIN_PIXELS_FOLHA) {
        return descritor;
    }

    Alinhamento alinhamento = alinharFolha(pixels);
    descritoresForma(descritor, folha, alinhamento);

    int largura = alinhamento.x_maximo - alinhamento.x_minimo + 1;
    int altura = alinhamento.y_maximo - alinhamento.y_minimo + 1;

    // máscara da folha e do interior (folha fina usa a folha toda)
    vector<uint8_t> mascara = mascaraDaFolha(pixels, alinhamento, largura, altura);
    int raio = max(RAIO_INTERIOR_MIN, (int)(alinhamento.comprimento / DIVISOR_RAIO_INTERIOR));
    vector<uint8_t> regiao = mascaraInterior(mascara, largura, altura, raio);

    int quantidade_pixels_interior = 0;
    for (int i = 0; i < (int)regiao.size(); i++) {
        quantidade_pixels_interior += regiao[i];
    }
    if (quantidade_pixels_interior < MIN_PIXELS_INTERIOR) {
        regiao = mascara;
    }

    // cinza e cor com balanço de branco
    vector<float> cinza(largura * altura, 0);
    vector<CorPixel> cores(largura * altura);
    for (int y = 0; y < altura; y++) {
        for (int x = 0; x < largura; x++) {
            uint8_t* pixel = imagem.pixel(x + alinhamento.x_minimo, y + alinhamento.y_minimo);
            double vermelho = min(1.0, pixel[0] / fundo.vermelho);
            double verde = min(1.0, pixel[1] / fundo.verde);
            double azul = min(1.0, pixel[2] / fundo.azul);
            int indice = y * largura + x;
            cores[indice].vermelho = vermelho;
            cores[indice].verde = verde;
            cores[indice].azul = azul;
            cinza[indice] = 0.299 * vermelho + 0.587 * verde + 0.114 * azul;
        }
    }

    descritoresCor(descritor, cores, cinza, regiao);

    bool tem_pixels = false;
    for (int i = 0; i < (int)regiao.size(); i++) {
        if (regiao[i]) {
            tem_pixels = true;
            break;
        }
    }
    if (!tem_pixels) {
        return descritor;
    }

    descritor[D_TEXTURA] = calcularTextura(cinza, regiao, largura, altura, alinhamento.comprimento);
    return descritor;
}
