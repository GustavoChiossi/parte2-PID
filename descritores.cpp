#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

using namespace std;

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

const int NB_PERFIL = 10;
const int N_DESC = 6 + NB_PERFIL + 9;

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

struct CorFundo {
    double r = 255, g = 255, b = 255;
};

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

static double medianaDe(vector<double>& v) {
    if (v.empty()) return 0;
    size_t meio = v.size() / 2;
    nth_element(v.begin(), v.begin() + meio, v.end());
    return v[meio];
}

// cor do fundo = mediana dos pixels que não pertencem a nenhuma folha usada para o balanço de branco
// (as fotos têm iluminações diferentes)
CorFundo estimarFundo(ImagemRGB& imagem, vector<Folha>& folhas) {
    vector<uint8_t> ocupado(imagem.largura * imagem.altura, 0);

    for (int i = 0; i < (int)folhas.size(); i++) {
        for (int j = 0; j < (int)folhas[i].pixels.size(); j++) {
            ocupado[folhas[i].pixels[j].y * imagem.largura + folhas[i].pixels[j].x] = 1;
        }
    }

    vector<double> r, g, b;
    for (int y = 0; y < imagem.altura; y += 5) {
        for (int x = 0; x < imagem.largura; x += 5) {
            if (ocupado[y * imagem.largura + x]) continue;
            uint8_t* p = imagem.pixel(x, y);
            r.push_back(p[0]);
            g.push_back(p[1]);
            b.push_back(p[2]);
        }
    }

    CorFundo fundo;
    if (!r.empty()) {
        fundo.r = max(1.0, medianaDe(r));
        fundo.g = max(1.0, medianaDe(g));
        fundo.b = max(1.0, medianaDe(b));
    }
    return fundo;
}

static double produtoVetorial(PontoD o, PontoD a, PontoD b) {
    return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
}

// fecho convexo (monotone chain); devolve area e perimetro do poligono
static void fechoConvexo(vector<Ponto>& pontos, double& area, double& perimetro) {
    vector<PontoD> p;
    for (int i = 0; i < (int)pontos.size(); i++) p.push_back({(double)pontos[i].x, (double)pontos[i].y});
    sort(p.begin(), p.end(), [](const PontoD& a, const PontoD& b) { return a.x < b.x || (a.x == b.x && a.y < b.y); });
    p.erase(unique(p.begin(), p.end(), [](const PontoD& a, const PontoD& b) { return a.x == b.x && a.y == b.y; }), p.end());

    area = 0;
    perimetro = 0;
    int n = (int)p.size();
    if (n < 3) return;

    vector<PontoD> h(2 * n);
    int k = 0;
    for (int i = 0; i < n; i++) {
        while (k >= 2 && produtoVetorial(h[k - 2], h[k - 1], p[i]) <= 0) k--;
        h[k++] = p[i];
    }
    for (int i = n - 2, t = k + 1; i >= 0; i--) {
        while (k >= t && produtoVetorial(h[k - 2], h[k - 1], p[i]) <= 0) k--;
        h[k++] = p[i];
    }
    k--;

    for (int i = 0; i < k; i++) {
        PontoD a = h[i], b = h[(i + 1) % k];
        area += a.x * b.y - b.x * a.y;
        perimetro += sqrt((b.x - a.x) * (b.x - a.x) + (b.y - a.y) * (b.y - a.y));
    }
    area = fabs(area) / 2;
}

// rgb (0..1) -> matiz em graus, saturação e valor
static void rgbParaHsv(double r, double g, double b, double& h, double& s, double& v) {
    double maior = max(r, max(g, b));
    double menor = min(r, min(g, b));
    double delta = maior - menor;

    v = maior;
    if (maior > 1e-9) s = delta / maior;
    else s = 0;

    if (delta < 1e-9) h = 0;
    else if (maior == r) h = 60 * fmod((g - b) / delta + 6, 6);
    else if (maior == g) h = 60 * ((b - r) / delta + 2);
    else h = 60 * ((r - g) / delta + 4);
}

// centro, eixos principais e coordenadas u (eixo maior) e v (eixo menor) de cada pixel.
// O lado mais fino fica em u positivo, então o perfil não depende de qual
// extremidade (base/ápice) caiu primeiro.
static Alinhamento alinharFolha(vector<Ponto>& px) {
    Alinhamento al;
    int n = (int)px.size();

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

    double terceiro = 0;
    for (int i = 0; i < n; i++) {
        double du = al.u[i] - umedio;
        terceiro += du * du * du;
    }
    if (terceiro < 0) {
        for (int i = 0; i < n; i++) al.u[i] = -al.u[i];
        umedio = -umedio;
    }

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
    double L = al.comprimento;
    double W = al.largura;
    double area = n;

    d[D_ASPECTO] = W / L;
    d[D_EXTENSAO] = area / (L * W);

    double areaFecho;
    double perimetroFecho;
    fechoConvexo(folha.contornoMorfologico, areaFecho, perimetroFecho);
    areaFecho += perimetroFecho / 2 + 1;  // o fecho dos centros dos pixels subestima a area
    d[D_SOLIDEZ] = min(1.0, area / areaFecho);

    double nb = (double)folha.contornoMorfologico.size();
    d[D_CIRCULARIDADE] = 4 * M_PI * area / (nb * nb);
    if (perimetroFecho > 0) d[D_RUGOSIDADE] = nb / perimetroFecho;
    else d[D_RUGOSIDADE] = 1;
    d[D_ASSIMETRIA] = (al.umedio - al.umin) / L;

    vector<double> perfil(NB_PERFIL, 0.0);
    for (int i = 0; i < n; i++) {
        int k = (int)((al.u[i] - al.umin) / L * NB_PERFIL);
        if (k >= NB_PERFIL) k = NB_PERFIL - 1;
        perfil[k]++;
    }
    for (int k = 0; k < NB_PERFIL; k++) d[D_PERFIL + k] = perfil[k] / (L / NB_PERFIL) / L;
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

static bool ehVermelho(double h, double sat) {
    return sat > SATURACAO_MIN && (h < MATIZ_VERMELHO_MAX || h > MATIZ_VERMELHO_MIN);
}

static bool ehLima(double h, double sat, double val) {
    return sat > SATURACAO_MIN && h > MATIZ_LIMA_MIN && h < MATIZ_LIMA_MAX && val > VALOR_LIMA_MIN;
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

    for (int i = 0; i < (int)mascara.size(); i++) {
        if (!mascara[i]) continue;
        ni++;
        sr += cores[i].r;
        sg += cores[i].g;
        sb += cores[i].b;
        cinzas.push_back(cinza[i]);

        double h, sat, val;
        rgbParaHsv(cores[i].r, cores[i].g, cores[i].b, h, sat, val);
        if (ehVermelho(h, sat)) nVermelho++;
        if (ehLima(h, sat, val)) nLima++;
    }
    if (ni == 0) return;

    d[D_COR_R] = sr / ni;
    d[D_COR_G] = sg / ni;
    d[D_COR_B] = sb / ni;

    double media = 0;
    for (int i = 0; i < (int)cinzas.size(); i++) media += cinzas[i];
    media /= cinzas.size();
    double var = 0;
    for (int i = 0; i < (int)cinzas.size(); i++) var += (cinzas[i] - media) * (cinzas[i] - media);
    d[D_CONTRASTE] = sqrt(var / cinzas.size());
    d[D_FRAC_VERMELHO] = (double)nVermelho / ni;
    d[D_FRAC_LIMA] = (double)nLima / ni;

    // brilho especular: folhas lustrosas (araçá) têm manchas bem mais claras que o resto
    vector<double> copia = cinzas;
    double mediana = medianaDe(copia);
    int nBrilho = 0;
    for (int i = 0; i < (int)cinzas.size(); i++) {
        if (cinzas[i] > mediana + LIMIAR_BRILHO) nBrilho++;
    }
    d[D_BRILHO] = (double)nBrilho / ni;
    size_t p95 = (size_t)(cinzas.size() * PERCENTIL_BRILHO);
    nth_element(cinzas.begin(), cinzas.begin() + p95, cinzas.end());
    d[D_BRILHO_P95] = cinzas[p95] - mediana;
}

// d[24]: variação de intensidade numa escala proporcional ao tamanho da folha
static double calcularTextura(vector<float>& cinza, vector<uint8_t>& mascara, int largura, int altura, double comprimento) {
    int passo = max(1, (int)(comprimento / DIVISOR_PASSO_TEXTURA));
    double somaGrad = 0;
    int nGrad = 0;
    for (int y = 0; y + passo < altura; y++) {
        for (int x = 0; x + passo < largura; x++) {
            int idx = y * largura + x;
            if (!mascara[idx] || !mascara[idx + passo] || !mascara[idx + passo * largura]) continue;
            somaGrad += fabs(cinza[idx + passo] - cinza[idx]) + fabs(cinza[idx + passo * largura] - cinza[idx]);
            nGrad++;
        }
    }
    if (nGrad == 0) return 0;
    return somaGrad / nGrad;
}

vector<double> calcularDescritores(ImagemRGB& imagem, Folha& folha, CorFundo& fundo) {
    vector<double> d(N_DESC, 0.0);
    vector<Ponto>& px = folha.pixels;
    if ((int)px.size() < MIN_PIXELS_FOLHA) return d;

    Alinhamento al = alinharFolha(px);
    descritoresForma(d, folha, al);

    int largura = al.xmax - al.xmin + 1;
    int altura = al.ymax - al.ymin + 1;

    // máscara da folha e do interior; se o interior for muito pequeno (folha fina), usa a folha toda
    vector<uint8_t> mascara = mascaraDaFolha(px, al, largura, altura);
    int raio = max(RAIO_INTERIOR_MIN, (int)(al.comprimento / DIVISOR_RAIO_INTERIOR));
    vector<uint8_t> regiao = mascaraInterior(mascara, largura, altura, raio);

    int nInterior = 0;
    for (int i = 0; i < (int)regiao.size(); i++) nInterior += regiao[i];
    if (nInterior < MIN_PIXELS_INTERIOR) regiao = mascara;

    // imagem em cinza (0..1) e cor (0..1) com balanço de branco
    vector<float> cinza(largura * altura, 0);
    vector<CorPixel> cores(largura * altura);
    for (int y = 0; y < altura; y++) {
        for (int x = 0; x < largura; x++) {
            uint8_t* p = imagem.pixel(x + al.xmin, y + al.ymin);
            double rr = min(1.0, p[0] / fundo.r);
            double gg = min(1.0, p[1] / fundo.g);
            double bb = min(1.0, p[2] / fundo.b);
            int idx = y * largura + x;
            cores[idx].r = rr;
            cores[idx].g = gg;
            cores[idx].b = bb;
            cinza[idx] = 0.299 * rr + 0.587 * gg + 0.114 * bb;
        }
    }

    descritoresCor(d, cores, cinza, regiao);

    bool temPixels = false;
    for (int i = 0; i < (int)regiao.size(); i++) {
        if (regiao[i]) { temPixels = true; break; }
    }
    if (!temPixels) return d;

    d[D_TEXTURA] = calcularTextura(cinza, regiao, largura, altura, al.comprimento);
    return d;
}
