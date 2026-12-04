// descritores.cpp
// Transforma cada folha em um vetor de 25 números (descritores): 16 de forma e 9 de cor/textura.
// Esse vetor é a entrada da rede neural (rna.cpp); a parte de forma também é usada no
// agrupamento (agrupamento.cpp).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

using namespace std;

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// quantidade de faixas do perfil de largura e total de descritores (6 forma + 10 perfil + 9 cor)
const int NB_PERFIL = 10;
const int N_DESC = 6 + NB_PERFIL + 9;

// nome de cada descritor, na mesma ordem do vetor
const char* NOMES_DESC[N_DESC] = {
    "aspecto", "extensao", "solidez", "circularidade", "rugosidade", "assimetria",
    "perfil0", "perfil1", "perfil2", "perfil3", "perfil4",
    "perfil5", "perfil6", "perfil7", "perfil8", "perfil9",
    "R", "G", "B", "contraste", "fracVermelho", "fracLima", "brilho", "brilhoP95", "textura"
};

// posições dos descritores no vetor (a ordem não pode mudar: a rede e o agrupamento dependem dela)
enum Descritor {
    D_ASPECTO = 0,
    D_EXTENSAO,
    D_SOLIDEZ,
    D_CIRCULARIDADE,
    D_RUGOSIDADE,
    D_ASSIMETRIA,
    D_PERFIL,                           // 10 posições: D_PERFIL .. D_PERFIL + NB_PERFIL - 1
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

// garante, já na compilação, que o enum e N_DESC têm o mesmo tamanho
static_assert(D_TEXTURA + 1 == N_DESC, "N_DESC não bate com o enum Descritor");

// limites e parâmetros
const int MIN_PIXELS_FOLHA = 10;          // abaixo disso a folha é ignorada
const int MIN_PIXELS_INTERIOR = 20;       // abaixo disso usa a folha toda
const int DIVISOR_RAIO_INTERIOR = 50;     // raio da erosão = comprimento / 50
const int RAIO_INTERIOR_MIN = 2;
const int DIVISOR_PASSO_TEXTURA = 100;    // passo do gradiente = comprimento / 100
const double SATURACAO_MIN = 0.35;
const double MATIZ_VERMELHO_MAX = 20;
const double MATIZ_VERMELHO_MIN = 340;
const double MATIZ_LIMA_MIN = 55;
const double MATIZ_LIMA_MAX = 95;
const double VALOR_LIMA_MIN = 0.55;
const double LIMIAR_BRILHO = 0.15;
const double PERCENTIL_BRILHO = 0.95;

// cor do fundo da foto (usada no balanço de branco)
struct CorFundo {
    double r = 255, g = 255, b = 255;
};

// ponto com coordenadas reais (usado no fecho convexo)
struct PontoD {
    double x, y;
};

// cor (0..1) de um pixel já com balanço de branco
struct CorPixel {
    float r = 0, g = 0, b = 0;
};

// folha alinhada pelos eixos principais
struct Alinhamento {
    int xmin = 0, xmax = 0, ymin = 0, ymax = 0;  // caixa envolvente na imagem
    vector<double> u, v;                         // coordenadas no eixo maior e no menor
    double umin = 0, umedio = 0;
    double comprimento = 1, largura = 1;
};

// mediana de um vetor (reordena parcialmente o vetor recebido)
static double medianaDe(vector<double>& v) {
    if (v.empty()) {
        return 0;
    }
    size_t meio = v.size() / 2;
    nth_element(v.begin(), v.begin() + meio, v.end());
    return v[meio];
}

// cor do fundo = mediana dos pixels que não pertencem a nenhuma folha (amostrando 1 a cada 5),
// usada para o balanço de branco (as fotos têm iluminações diferentes)
CorFundo estimarFundo(ImagemRGB& imagem, vector<Folha>& folhas) {
    vector<uint8_t> ocupado(imagem.largura * imagem.altura, 0);

    // marca os pixels que pertencem a alguma folha
    for (int i = 0; i < (int)folhas.size(); i++) {
        for (int j = 0; j < (int)folhas[i].pixels.size(); j++) {
            ocupado[folhas[i].pixels[j].y * imagem.largura + folhas[i].pixels[j].x] = 1;
        }
    }

    vector<double> r, g, b;
    for (int y = 0; y < imagem.altura; y += 5) {
        for (int x = 0; x < imagem.largura; x += 5) {
            if (ocupado[y * imagem.largura + x]) {
                continue;
            }
            uint8_t* p = imagem.pixel(x, y);
            r.push_back(p[0]);
            g.push_back(p[1]);
            b.push_back(p[2]);
        }
    }

    // mínimo 1 para evitar divisão por zero no balanço de branco
    CorFundo fundo;
    if (!r.empty()) {
        fundo.r = max(1.0, medianaDe(r));
        fundo.g = max(1.0, medianaDe(g));
        fundo.b = max(1.0, medianaDe(b));
    }
    return fundo;
}

// produto vetorial de (o->a) x (o->b): positivo quando o->a->b gira no sentido anti-horário
static double produtoVetorial(PontoD o, PontoD a, PontoD b) {
    return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
}

// fecho convexo (monotone chain); devolve area e perimetro do poligono
// o fecho é o menor polígono convexo que envolve a folha ("elástico" em volta dela)
static void fechoConvexo(vector<Ponto>& pontos, double& area, double& perimetro) {
    vector<PontoD> p;
    for (int i = 0; i < (int)pontos.size(); i++) {
        p.push_back({(double)pontos[i].x, (double)pontos[i].y});
    }
    // ordena por x (e por y no empate) e remove pontos repetidos
    sort(p.begin(), p.end(), [](const PontoD& a, const PontoD& b) {
        return a.x < b.x || (a.x == b.x && a.y < b.y);
    });
    p.erase(unique(p.begin(), p.end(), [](const PontoD& a, const PontoD& b) {
        return a.x == b.x && a.y == b.y;
    }), p.end());

    area = 0;
    perimetro = 0;
    int n = (int)p.size();
    if (n < 3) {
        return;
    }

    vector<PontoD> fecho(2 * n);
    int k = 0;
    // primeira metade do fecho (da esquerda para a direita)
    for (int i = 0; i < n; i++) {
        while (k >= 2 && produtoVetorial(fecho[k - 2], fecho[k - 1], p[i]) <= 0) {
            k--;
        }
        fecho[k++] = p[i];
    }
    // segunda metade do fecho (da direita para a esquerda)
    for (int i = n - 2, t = k + 1; i >= 0; i--) {
        while (k >= t && produtoVetorial(fecho[k - 2], fecho[k - 1], p[i]) <= 0) {
            k--;
        }
        fecho[k++] = p[i];
    }
    k--;  // o último ponto repete o primeiro

    // área (fórmula de Gauss / shoelace) e perímetro do polígono
    for (int i = 0; i < k; i++) {
        PontoD a = fecho[i], b = fecho[(i + 1) % k];
        area += a.x * b.y - b.x * a.y;
        perimetro += sqrt((b.x - a.x) * (b.x - a.x) + (b.y - a.y) * (b.y - a.y));
    }
    area = fabs(area) / 2;
}

// rgb (0..1) -> matiz em graus (0..360), saturação e valor (0..1)
static void rgbParaHsv(double r, double g, double b, double& matiz, double& saturacao, double& valor) {
    double maior = max(r, max(g, b));
    double menor = min(r, min(g, b));
    double delta = maior - menor;

    valor = maior;
    if (maior > 1e-9) {
        saturacao = delta / maior;
    } else {
        saturacao = 0;
    }

    if (delta < 1e-9) {
        matiz = 0;
    } else if (maior == r) {
        matiz = 60 * fmod((g - b) / delta + 6, 6);
    } else if (maior == g) {
        matiz = 60 * ((b - r) / delta + 2);
    } else {
        matiz = 60 * ((r - g) / delta + 4);
    }
}

// centro, eixos principais e coordenadas u (eixo maior) e v (eixo menor) de cada pixel.
// O lado mais fino fica em u positivo, então o perfil não depende de qual
// extremidade (base/ápice) caiu primeiro. Assim a medida não depende da rotação da folha na foto.
static Alinhamento alinharFolha(vector<Ponto>& px) {
    Alinhamento al;
    int n = (int)px.size();

    // centroide e caixa envolvente
    double cx = 0;
    double cy = 0;
    al.xmin = px[0].x;
    al.xmax = px[0].x;
    al.ymin = px[0].y;
    al.ymax = px[0].y;
    for (int i = 0; i < n; i++) {
        cx += px[i].x;
        cy += px[i].y;
        al.xmin = min(al.xmin, px[i].x);
        al.xmax = max(al.xmax, px[i].x);
        al.ymin = min(al.ymin, px[i].y);
        al.ymax = max(al.ymax, px[i].y);
    }
    cx /= n;
    cy /= n;

    // momentos de segunda ordem -> ângulo do eixo principal (direção de maior espalhamento)
    double m20 = 0;
    double m02 = 0;
    double m11 = 0;
    for (int i = 0; i < n; i++) {
        double dx = px[i].x - cx;
        double dy = px[i].y - cy;
        m20 += dx * dx;
        m02 += dy * dy;
        m11 += dx * dy;
    }
    double angulo = 0.5 * atan2(2 * m11, m20 - m02);
    double c = cos(angulo);
    double s = sin(angulo);

    // rotação: projeta cada pixel no eixo maior (u) e no menor (v)
    al.u.resize(n);
    al.v.resize(n);
    double umedio = 0;
    for (int i = 0; i < n; i++) {
        double dx = px[i].x - cx;
        double dy = px[i].y - cy;
        al.u[i] = dx * c + dy * s;
        al.v[i] = -dx * s + dy * c;
        umedio += al.u[i];
    }
    umedio /= n;

    // terceiro momento em u: o sinal indica para que lado está a parte mais fina; se negativo, espelha
    double terceiro = 0;
    for (int i = 0; i < n; i++) {
        double du = al.u[i] - umedio;
        terceiro += du * du * du;
    }
    if (terceiro < 0) {
        for (int i = 0; i < n; i++) {
            al.u[i] = -al.u[i];
        }
        umedio = -umedio;
    }

    // limites nos dois eixos -> comprimento e largura da folha
    double umin = 1e18;
    double umax = -1e18;
    double vmin = 1e18;
    double vmax = -1e18;
    for (int i = 0; i < n; i++) {
        umin = min(umin, al.u[i]);
        umax = max(umax, al.u[i]);
        vmin = min(vmin, al.v[i]);
        vmax = max(vmax, al.v[i]);
    }

    al.umin = umin;
    al.umedio = umedio;
    al.comprimento = umax - umin + 1;
    al.largura = vmax - vmin + 1;
    return al;
}

// d[0] a d[15]: aspecto, extensão, solidez, circularidade, rugosidade, assimetria e perfil
static void descritoresForma(vector<double>& d, Folha& folha, Alinhamento& al) {
    int n = (int)folha.pixels.size();
    double comprimento = al.comprimento;
    double largura = al.largura;
    double area = n;

    // aspecto: folha estreita (perto de 0) ou arredondada (perto de 1)
    d[D_ASPECTO] = largura / comprimento;
    // extensão: quanto da caixa alinhada a folha ocupa
    d[D_EXTENSAO] = area / (comprimento * largura);

    // solidez: área da folha / área do fecho convexo (recortes e lóbulos diminuem o valor)
    double areaFecho;
    double perimetroFecho;
    fechoConvexo(folha.contornoMorfologico, areaFecho, perimetroFecho);
    areaFecho += perimetroFecho / 2 + 1;  // o fecho dos centros dos pixels subestima a area
    d[D_SOLIDEZ] = min(1.0, area / areaFecho);

    // circularidade: 4*pi*área / perímetro² (1 = círculo); nb = pixels da borda
    double nb = (double)folha.contornoMorfologico.size();
    d[D_CIRCULARIDADE] = 4 * M_PI * area / (nb * nb);

    // rugosidade: perímetro da borda / perímetro do fecho (bordas serrilhadas aumentam o valor)
    if (perimetroFecho > 0) {
        d[D_RUGOSIDADE] = nb / perimetroFecho;
    } else {
        d[D_RUGOSIDADE] = 1;
    }

    // assimetria: posição do centro de massa ao longo do comprimento (0..1)
    d[D_ASSIMETRIA] = (al.umedio - al.umin) / comprimento;

    // perfil: quantos pixels caem em cada uma das NB_PERFIL faixas ao longo do comprimento
    vector<double> perfil(NB_PERFIL, 0.0);
    for (int i = 0; i < n; i++) {
        int k = (int)((al.u[i] - al.umin) / comprimento * NB_PERFIL);
        if (k >= NB_PERFIL) {
            k = NB_PERFIL - 1;
        }
        perfil[k]++;
    }
    // largura média de cada faixa, dividida pelo comprimento (não depende do tamanho da folha)
    for (int k = 0; k < NB_PERFIL; k++) {
        d[D_PERFIL + k] = perfil[k] / (comprimento / NB_PERFIL) / comprimento;
    }
}

// máscara binária da folha dentro da caixa envolvente
static vector<uint8_t> mascaraDaFolha(vector<Ponto>& px, Alinhamento& al, int largura, int altura) {
    vector<uint8_t> mascara(largura * altura, 0);
    for (int i = 0; i < (int)px.size(); i++) {
        mascara[(px[i].y - al.ymin) * largura + (px[i].x - al.xmin)] = 1;
    }
    return mascara;
}

// interior da folha (sem a borda, que mistura folha e fundo).
// Ideia: a tabela de somas acumuladas (imagem integral) dá a soma de qualquer
// retângulo da máscara em O(1). Um pixel é interior se a janela (2r+1)x(2r+1)
// ao redor dele está toda dentro da folha, ou seja, a soma é (2r+1)^2.
static vector<uint8_t> mascaraInterior(vector<uint8_t>& mascara, int largura, int altura, int raio) {
    // soma[(y+1)*w + (x+1)] = soma da máscara no retângulo de (0,0) até (x,y)
    int w = largura + 1;
    vector<int> soma(w * (altura + 1), 0);
    for (int y = 0; y < altura; y++) {
        for (int x = 0; x < largura; x++) {
            soma[(y + 1) * w + x + 1] = mascara[y * largura + x] + soma[y * w + x + 1] + soma[(y + 1) * w + x] - soma[y * w + x];
        }
    }

    int janela = (2 * raio + 1) * (2 * raio + 1);
    vector<uint8_t> interior(largura * altura, 0);
    for (int y = raio; y < altura - raio; y++) {
        for (int x = raio; x < largura - raio; x++) {
            int total = soma[(y + raio + 1) * w + x + raio + 1] - soma[(y - raio) * w + x + raio + 1]
            - soma[(y + raio + 1) * w + x - raio] + soma[(y - raio) * w + x - raio];
            interior[y * largura + x] = (total == janela);
        }
    }
    return interior;
}

// pixel vermelho: cor saturada com matiz perto de 0° (ex.: manchas do coleus)
static bool ehVermelho(double matiz, double sat) {
    return sat > SATURACAO_MIN && (matiz < MATIZ_VERMELHO_MAX || matiz > MATIZ_VERMELHO_MIN);
}

// pixel verde-limão: cor saturada e clara com matiz entre amarelo e verde
static bool ehLima(double matiz, double sat, double val) {
    return sat > SATURACAO_MIN && matiz > MATIZ_LIMA_MIN && matiz < MATIZ_LIMA_MAX && val > VALOR_LIMA_MIN;
}

// d[16] a d[23]: cor média, contraste, frações de vermelho e lima, brilho
static void descritoresCor(vector<double>& d, vector<CorPixel>& cores, vector<float>& cinza, vector<uint8_t>& mascara) {
    vector<double> cinzas;
    double sr = 0;
    double sg = 0;
    double sb = 0;
    int ni = 0;
    int nVermelho = 0;
    int nLima = 0;

    // soma das cores e contagem de pixels vermelhos/lima dentro da máscara
    for (int i = 0; i < (int)mascara.size(); i++) {
        if (!mascara[i]) {
            continue;
        }
        ni++;
        sr += cores[i].r;
        sg += cores[i].g;
        sb += cores[i].b;
        cinzas.push_back(cinza[i]);

        double matiz, sat, val;
        rgbParaHsv(cores[i].r, cores[i].g, cores[i].b, matiz, sat, val);
        if (ehVermelho(matiz, sat)) {
            nVermelho++;
        }
        if (ehLima(matiz, sat, val)) {
            nLima++;
        }
    }
    if (ni == 0) {
        return;
    }

    d[D_COR_R] = sr / ni;
    d[D_COR_G] = sg / ni;
    d[D_COR_B] = sb / ni;

    // contraste = desvio padrão da intensidade (cinza)
    double media = 0;
    for (int i = 0; i < (int)cinzas.size(); i++) {
        media += cinzas[i];
    }
    media /= cinzas.size();
    double var = 0;
    for (int i = 0; i < (int)cinzas.size(); i++) {
        var += (cinzas[i] - media) * (cinzas[i] - media);
    }
    d[D_CONTRASTE] = sqrt(var / cinzas.size());
    d[D_FRAC_VERMELHO] = (double)nVermelho / ni;
    d[D_FRAC_LIMA] = (double)nLima / ni;

    // brilho especular: folhas lustrosas (araçá) têm manchas bem mais claras que o resto
    vector<double> copia = cinzas;
    double mediana = medianaDe(copia);
    int nBrilho = 0;
    for (int i = 0; i < (int)cinzas.size(); i++) {
        if (cinzas[i] > mediana + LIMIAR_BRILHO) {
            nBrilho++;
        }
    }
    d[D_BRILHO] = (double)nBrilho / ni;
    // percentil 95 da intensidade, em relação à mediana
    size_t p95 = (size_t)(cinzas.size() * PERCENTIL_BRILHO);
    nth_element(cinzas.begin(), cinzas.begin() + p95, cinzas.end());
    d[D_BRILHO_P95] = cinzas[p95] - mediana;
}

// d[24]: variação de intensidade numa escala proporcional ao tamanho da folha
// (média das diferenças de cinza entre cada pixel e seus vizinhos à direita e abaixo)
static double calcularTextura(vector<float>& cinza, vector<uint8_t>& mascara, int largura, int altura, double comprimento) {
    int passo = max(1, (int)(comprimento / DIVISOR_PASSO_TEXTURA));
    double somaGrad = 0;
    int nGrad = 0;
    for (int y = 0; y + passo < altura; y++) {
        for (int x = 0; x + passo < largura; x++) {
            int indice = y * largura + x;
            // só usa pontos em que os três pixels estão dentro da máscara
            if (!mascara[indice] || !mascara[indice + passo] || !mascara[indice + passo * largura]) {
                continue;
            }
            somaGrad += fabs(cinza[indice + passo] - cinza[indice]) + fabs(cinza[indice + passo * largura] - cinza[indice]);
            nGrad++;
        }
    }
    if (nGrad == 0) {
        return 0;
    }
    return somaGrad / nGrad;
}

// função principal do arquivo: calcula os 25 descritores de uma folha
vector<double> calcularDescritores(ImagemRGB& imagem, Folha& folha, CorFundo& fundo) {
    vector<double> d(N_DESC, 0.0);
    vector<Ponto>& px = folha.pixels;
    if ((int)px.size() < MIN_PIXELS_FOLHA) {
        return d;
    }

    Alinhamento al = alinharFolha(px);
    descritoresForma(d, folha, al);

    int largura = al.xmax - al.xmin + 1;
    int altura = al.ymax - al.ymin + 1;

    // máscara da folha e do interior; se o interior for muito pequeno (folha fina), usa a folha toda
    vector<uint8_t> mascara = mascaraDaFolha(px, al, largura, altura);
    int raio = max(RAIO_INTERIOR_MIN, (int)(al.comprimento / DIVISOR_RAIO_INTERIOR));
    vector<uint8_t> regiao = mascaraInterior(mascara, largura, altura, raio);

    int nInterior = 0;
    for (int i = 0; i < (int)regiao.size(); i++) {
        nInterior += regiao[i];
    }
    if (nInterior < MIN_PIXELS_INTERIOR) {
        regiao = mascara;
    }

    // imagem em cinza (0..1) e cor (0..1) com balanço de branco (divide pela cor do fundo)
    vector<float> cinza(largura * altura, 0);
    vector<CorPixel> cores(largura * altura);
    for (int y = 0; y < altura; y++) {
        for (int x = 0; x < largura; x++) {
            uint8_t* p = imagem.pixel(x + al.xmin, y + al.ymin);
            double rr = min(1.0, p[0] / fundo.r);
            double gg = min(1.0, p[1] / fundo.g);
            double bb = min(1.0, p[2] / fundo.b);
            int indice = y * largura + x;
            cores[indice].r = rr;
            cores[indice].g = gg;
            cores[indice].b = bb;
            cinza[indice] = 0.299 * rr + 0.587 * gg + 0.114 * bb;
        }
    }

    descritoresCor(d, cores, cinza, regiao);

    bool temPixels = false;
    for (int i = 0; i < (int)regiao.size(); i++) {
        if (regiao[i]) {
            temPixels = true;
            break;
        }
    }
    if (!temPixels) {
        return d;
    }

    d[D_TEXTURA] = calcularTextura(cinza, regiao, largura, altura, al.comprimento);
    return d;
}
