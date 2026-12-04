#include <algorithm>
#include <cmath>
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

struct CorFundo {
    double r = 255, g = 255, b = 255;
};

static double medianaDe(vector<double>& v) {
    if (v.empty()) return 0;
    size_t meio = v.size() / 2;
    nth_element(v.begin(), v.begin() + meio, v.end());
    return v[meio];
}

// cor do fundo = mediana dos pixels que não pertencem a nenhuma folha
// usada para o balanço de branco (as fotos têm iluminações diferentes)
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

struct PontoD {
    double x, y;
};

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
    double maior = max(r, max(g, b)), menor = min(r, min(g, b)), delta = maior - menor;
    v = maior;
    s = maior > 1e-9 ? delta / maior : 0;
    if (delta < 1e-9) h = 0;
    else if (maior == r) h = 60 * fmod((g - b) / delta + 6, 6);
    else if (maior == g) h = 60 * ((b - r) / delta + 2);
    else h = 60 * ((r - g) / delta + 4);
}

vector<double> calcularDescritores(ImagemRGB& imagem, Folha& folha, CorFundo& fundo) {
    vector<double> d(N_DESC, 0.0);
    vector<Ponto>& px = folha.pixels;
    int n = (int)px.size();
    if (n < 10) return d;

    // eixos principais
    double cx = 0, cy = 0;
    int xmin = px[0].x, xmax = px[0].x, ymin = px[0].y, ymax = px[0].y;
    for (int i = 0; i < n; i++) {
        cx += px[i].x;
        cy += px[i].y;
        xmin = min(xmin, px[i].x); xmax = max(xmax, px[i].x);
        ymin = min(ymin, px[i].y); ymax = max(ymax, px[i].y);
    }
    cx /= n;
    cy /= n;

    double m20 = 0, m02 = 0, m11 = 0;
    for (int i = 0; i < n; i++) {
        double dx = px[i].x - cx, dy = px[i].y - cy;
        m20 += dx * dx; m02 += dy * dy; m11 += dx * dy;
    }
    double angulo = 0.5 * atan2(2 * m11, m20 - m02);
    double c = cos(angulo), s = sin(angulo);

    vector<double> u(n), v(n);
    double umin = 1e18, umax = -1e18, vmin = 1e18, vmax = -1e18, umedio = 0;
    for (int i = 0; i < n; i++) {
        double dx = px[i].x - cx, dy = px[i].y - cy;
        u[i] = dx * c + dy * s;
        v[i] = -dx * s + dy * c;
        umedio += u[i];
    }
    umedio /= n;

    // assimetria: o lado mais fino fica em u positivo, assim o perfil não depende
    // de qual extremidade (base/ápice) caiu primeiro
    double terceiro = 0;
    for (int i = 0; i < n; i++) terceiro += (u[i] - umedio) * (u[i] - umedio) * (u[i] - umedio);
    if (terceiro < 0) {
        for (int i = 0; i < n; i++) u[i] = -u[i];
        umedio = -umedio;
    }
    for (int i = 0; i < n; i++) {
        umin = min(umin, u[i]); umax = max(umax, u[i]);
        vmin = min(vmin, v[i]); vmax = max(vmax, v[i]);
    }

    double L = umax - umin + 1, W = vmax - vmin + 1;
    double area = n;

    // forma
    d[0] = W / L;
    d[1] = area / (L * W);

    double areaFecho, perimetroFecho;
    fechoConvexo(folha.contornoMorfologico, areaFecho, perimetroFecho);
    areaFecho += perimetroFecho / 2 + 1;  // o fecho dos centros dos pixels subestima a area
    d[2] = min(1.0, area / areaFecho);

    double nb = (double)folha.contornoMorfologico.size();
    d[3] = 4 * M_PI * area / (nb * nb);
    d[4] = perimetroFecho > 0 ? nb / perimetroFecho : 1;
    d[5] = (umedio - umin) / L;

    vector<double> perfil(NB_PERFIL, 0.0);
    for (int i = 0; i < n; i++) {
        int k = (int)((u[i] - umin) / L * NB_PERFIL);
        if (k >= NB_PERFIL) k = NB_PERFIL - 1;
        perfil[k]++;
    }
    for (int k = 0; k < NB_PERFIL; k++) d[6 + k] = perfil[k] / (L / NB_PERFIL) / L;

    // interior da folha (sem a borda, que mistura folha e fundo)
    int larg = xmax - xmin + 1, alt = ymax - ymin + 1;
    vector<uint8_t> mascara(larg * alt, 0);
    for (int i = 0; i < n; i++) mascara[(px[i].y - ymin) * larg + (px[i].x - xmin)] = 1;

    // tabela de somas acumuladas: janela (2r+1)^2 toda dentro da folha => pixel interior
    int r = max(2, (int)(L / 50));
    vector<int> soma((larg + 1) * (alt + 1), 0);
    for (int y = 0; y < alt; y++) {
        for (int x = 0; x < larg; x++) {
            soma[(y + 1) * (larg + 1) + x + 1] = mascara[y * larg + x] + soma[y * (larg + 1) + x + 1] + soma[(y + 1) * (larg + 1) + x] - soma[y * (larg + 1) + x];
        }
    }
    vector<uint8_t> interior(larg * alt, 0);
    for (int y = r; y < alt - r; y++) {
        for (int x = r; x < larg - r; x++) {
            int total = soma[(y + r + 1) * (larg + 1) + x + r + 1] - soma[(y - r) * (larg + 1) + x + r + 1]
                      - soma[(y + r + 1) * (larg + 1) + x - r] + soma[(y - r) * (larg + 1) + x - r];
            interior[y * larg + x] = (total == (2 * r + 1) * (2 * r + 1));
        }
    }

    // imagem em cinza (0..1) e cor (0..1) com balanço de branco
    vector<float> cinza(larg * alt, 0), cr(larg * alt, 0), cg(larg * alt, 0), cb(larg * alt, 0);
    for (int y = 0; y < alt; y++) {
        for (int x = 0; x < larg; x++) {
            uint8_t* p = imagem.pixel(x + xmin, y + ymin);
            double rr = min(1.0, p[0] / fundo.r), gg = min(1.0, p[1] / fundo.g), bb = min(1.0, p[2] / fundo.b);
            cr[y * larg + x] = rr; cg[y * larg + x] = gg; cb[y * larg + x] = bb;
            cinza[y * larg + x] = 0.299 * rr + 0.587 * gg + 0.114 * bb;
        }
    }

    vector<double> cinzas;
    double sr = 0, sg = 0, sb = 0;
    int ni = 0, nVermelho = 0, nLima = 0;
    for (int y = 0; y < alt; y++) {
        for (int x = 0; x < larg; x++) {
            int idx = y * larg + x;
            if (!interior[idx]) continue;
            ni++;
            sr += cr[idx]; sg += cg[idx]; sb += cb[idx];
            cinzas.push_back(cinza[idx]);

            double h, sat, val;
            rgbParaHsv(cr[idx], cg[idx], cb[idx], h, sat, val);
            if (sat > 0.35 && (h < 20 || h > 340)) nVermelho++;
            if (sat > 0.35 && h > 55 && h < 95 && val > 0.55) nLima++;
        }
    }

    if (ni < 20) {  // folha muito fina: usa a folha toda
        for (int i = 0; i < larg * alt; i++) interior[i] = mascara[i];
        sr = sg = sb = 0; ni = 0; nVermelho = nLima = 0; cinzas.clear();
        for (int i = 0; i < larg * alt; i++) {
            if (!interior[i]) continue;
            ni++; sr += cr[i]; sg += cg[i]; sb += cb[i]; cinzas.push_back(cinza[i]);
            double h, sat, val;
            rgbParaHsv(cr[i], cg[i], cb[i], h, sat, val);
            if (sat > 0.35 && (h < 20 || h > 340)) nVermelho++;
            if (sat > 0.35 && h > 55 && h < 95 && val > 0.55) nLima++;
        }
    }
    if (ni == 0) return d;

    d[16] = sr / ni; d[17] = sg / ni; d[18] = sb / ni;

    double media = 0;
    for (int i = 0; i < (int)cinzas.size(); i++) media += cinzas[i];
    media /= cinzas.size();
    double var = 0;
    for (int i = 0; i < (int)cinzas.size(); i++) var += (cinzas[i] - media) * (cinzas[i] - media);
    d[19] = sqrt(var / cinzas.size());
    d[20] = (double)nVermelho / ni;
    d[21] = (double)nLima / ni;

    // brilho especular: folhas lustrosas (araçá) têm manchas bem mais claras que o resto
    vector<double> copia = cinzas;
    double mediana = medianaDe(copia);
    int nBrilho = 0;
    for (int i = 0; i < (int)cinzas.size(); i++) if (cinzas[i] > mediana + 0.15) nBrilho++;
    d[22] = (double)nBrilho / ni;
    size_t p95 = (size_t)(cinzas.size() * 0.95);
    nth_element(cinzas.begin(), cinzas.begin() + p95, cinzas.end());
    d[23] = cinzas[p95] - mediana;

    // textura: variação de intensidade numa escala proporcional ao tamanho da folha
    int passo = max(1, (int)(L / 100));
    double somaGrad = 0;
    int nGrad = 0;
    for (int y = 0; y + passo < alt; y++) {
        for (int x = 0; x + passo < larg; x++) {
            int idx = y * larg + x;
            if (!interior[idx] || !interior[idx + passo] || !interior[idx + passo * larg]) continue;
            somaGrad += fabs(cinza[idx + passo] - cinza[idx]) + fabs(cinza[idx + passo * larg] - cinza[idx]);
            nGrad++;
        }
    }
    d[24] = nGrad ? somaGrad / nGrad : 0;

    return d;
}
