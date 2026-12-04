#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

using namespace std;

const int RNA_OCULTOS = 16;
const int RNA_REDES = 5;            // tamanho do comitê
const int RNA_EPOCAS = 600;
const double RNA_TAXA = 0.01;       // taxa de aprendizado inicial (cai linearmente até 10%)
const double RNA_DECAIMENTO = 0.002;  // regularização L2
const double RNA_RUIDO = 0.15;      // desvio do ruído nas entradas padronizadas

// parâmetros de uma rede, num vetor só: W1[H*N] | b1[H] | W2[C*H] | b2[C]
const int RNA_N = N_DESC, RNA_H = RNA_OCULTOS, RNA_C = N_ESPECIES;
const int RNA_B1 = RNA_H * RNA_N;
const int RNA_W2 = RNA_B1 + RNA_H;
const int RNA_B2 = RNA_W2 + RNA_C * RNA_H;
const int RNA_P = RNA_B2 + RNA_C;

struct Rede {
    vector<double> p;
};

struct ModeloRNA {
    bool valido = false;
    vector<double> media, desvio;
    vector<Rede> redes;
};

// propagação: x[N] -> h[H] (oculta) e pr[C] (probabilidades)
static void propagar(const Rede& r, const double* x, double* h, double* pr) {
    const double* p = r.p.data();
    for (int j = 0; j < RNA_H; j++) {
        double s = p[RNA_B1 + j];
        for (int k = 0; k < RNA_N; k++) s += p[j * RNA_N + k] * x[k];
        h[j] = tanh(s);
    }
    double maior = -1e300;
    for (int c = 0; c < RNA_C; c++) {
        double s = p[RNA_B2 + c];
        for (int j = 0; j < RNA_H; j++) s += p[RNA_W2 + c * RNA_H + j] * h[j];
        pr[c] = s;
        maior = max(maior, s);
    }
    double soma = 0;
    for (int c = 0; c < RNA_C; c++) {
        pr[c] = exp(pr[c] - maior);
        soma += pr[c];
    }
    for (int c = 0; c < RNA_C; c++) pr[c] /= soma;
}

static Rede treinarRede(const vector<vector<double>>& X, const vector<int>& y, const vector<double>& peso, unsigned semente) {
    int n = (int)X.size();
    mt19937 rng(semente);
    normal_distribution<double> gauss(0.0, 1.0);

    Rede rede;
    rede.p.assign(RNA_P, 0.0);
    for (int i = 0; i < RNA_B1; i++) rede.p[i] = gauss(rng) / sqrt((double)RNA_N);
    for (int i = RNA_W2; i < RNA_B2; i++) rede.p[i] = gauss(rng) / sqrt((double)RNA_H);

    double somaPeso = 0;
    for (int i = 0; i < n; i++) somaPeso += peso[i];

    vector<double> g(RNA_P), m(RNA_P, 0.0), v(RNA_P, 0.0);
    double x[RNA_N], h[RNA_H], pr[RNA_C], dl[RNA_C];
    const double beta1 = 0.9, beta2 = 0.999;

    for (int epoca = 1; epoca <= RNA_EPOCAS; epoca++) {
        fill(g.begin(), g.end(), 0.0);

        for (int i = 0; i < n; i++) {
            for (int k = 0; k < RNA_N; k++) x[k] = X[i][k] + RNA_RUIDO * gauss(rng);
            propagar(rede, x, h, pr);

            // gradiente da entropia cruzada ponderada em relação aos logits
            for (int c = 0; c < RNA_C; c++) dl[c] = (pr[c] - (c == y[i] ? 1.0 : 0.0)) * peso[i] / somaPeso;

            for (int c = 0; c < RNA_C; c++) {
                g[RNA_B2 + c] += dl[c];
                for (int j = 0; j < RNA_H; j++) g[RNA_W2 + c * RNA_H + j] += dl[c] * h[j];
            }
            for (int j = 0; j < RNA_H; j++) {
                double dh = 0;
                for (int c = 0; c < RNA_C; c++) dh += dl[c] * rede.p[RNA_W2 + c * RNA_H + j];
                double dz = dh * (1.0 - h[j] * h[j]);
                g[RNA_B1 + j] += dz;
                for (int k = 0; k < RNA_N; k++) g[j * RNA_N + k] += dz * x[k];
            }
        }

        // L2 nos pesos (não nos vieses)
        for (int i = 0; i < RNA_B1; i++) g[i] += RNA_DECAIMENTO * rede.p[i];
        for (int i = RNA_W2; i < RNA_B2; i++) g[i] += RNA_DECAIMENTO * rede.p[i];

        // Adam
        double taxa = RNA_TAXA * (1.0 - 0.9 * (double)epoca / RNA_EPOCAS);
        double c1 = 1.0 - pow(beta1, epoca), c2 = 1.0 - pow(beta2, epoca);
        for (int i = 0; i < RNA_P; i++) {
            m[i] = beta1 * m[i] + (1 - beta1) * g[i];
            v[i] = beta2 * v[i] + (1 - beta2) * g[i] * g[i];
            rede.p[i] -= taxa * (m[i] / c1) / (sqrt(v[i] / c2) + 1e-8);
        }
    }
    return rede;
}

// pesos das amostras: 1 / (tamanho do grupo) / (grupos da espécie).
// grupo < 0 (desconhecido) conta como um grupo de uma amostra só.
static vector<double> pesosPorGrupo(const vector<Amostra>& amostras) {
    int n = (int)amostras.size();
    vector<long> chave(n);
    map<long, int> tamanho;
    for (int i = 0; i < n; i++) {
        chave[i] = amostras[i].grupo >= 0 ? amostras[i].grupo : 1000000L + i;
        tamanho[chave[i]]++;
    }
    vector<set<long>> gruposDaEspecie(N_ESPECIES);
    for (int i = 0; i < n; i++) gruposDaEspecie[amostras[i].especie].insert(chave[i]);

    vector<double> peso(n);
    for (int i = 0; i < n; i++) {
        peso[i] = 1.0 / tamanho[chave[i]] / (double)gruposDaEspecie[amostras[i].especie].size();
    }
    return peso;
}

ModeloRNA treinarRNA(const vector<Amostra>& amostras, unsigned semente = 1) {
    ModeloRNA modelo;
    int n = (int)amostras.size();
    if (n < 2) return modelo;

    modelo.media.assign(N_DESC, 0.0);
    modelo.desvio.assign(N_DESC, 0.0);
    for (int k = 0; k < N_DESC; k++) {
        for (int i = 0; i < n; i++) modelo.media[k] += amostras[i].d[k];
        modelo.media[k] /= n;
        for (int i = 0; i < n; i++) modelo.desvio[k] += (amostras[i].d[k] - modelo.media[k]) * (amostras[i].d[k] - modelo.media[k]);
        modelo.desvio[k] = sqrt(modelo.desvio[k] / n) + 1e-9;
    }

    vector<vector<double>> X(n, vector<double>(N_DESC));
    vector<int> y(n);
    for (int i = 0; i < n; i++) {
        for (int k = 0; k < N_DESC; k++) X[i][k] = (amostras[i].d[k] - modelo.media[k]) / modelo.desvio[k];
        y[i] = amostras[i].especie;
    }
    vector<double> peso = pesosPorGrupo(amostras);

    for (int r = 0; r < RNA_REDES; r++) modelo.redes.push_back(treinarRede(X, y, peso, semente * 1000 + r));
    modelo.valido = true;
    return modelo;
}

// média das probabilidades das redes do comitê
vector<double> probabilidadesRNA(const ModeloRNA& modelo, const vector<double>& descritor) {
    vector<double> media(RNA_C, 0.0);
    double x[RNA_N], h[RNA_H], pr[RNA_C];
    for (int k = 0; k < RNA_N; k++) x[k] = (descritor[k] - modelo.media[k]) / modelo.desvio[k];
    for (const Rede& r : modelo.redes) {
        propagar(r, x, h, pr);
        for (int c = 0; c < RNA_C; c++) media[c] += pr[c] / modelo.redes.size();
    }
    return media;
}

// espécie prevista; confianca = probabilidade da espécie vencedora
int classificarRNA(const ModeloRNA& modelo, const vector<double>& descritor, double* confianca = nullptr) {
    if (!modelo.valido) return -1;
    vector<double> prob = probabilidadesRNA(modelo, descritor);
    int melhor = (int)(max_element(prob.begin(), prob.end()) - prob.begin());
    if (confianca) *confianca = prob[melhor];
    return melhor;
}

bool salvarRNA(const ModeloRNA& modelo, const string& caminho) {
    ofstream f(caminho);
    if (!f) return false;
    f << setprecision(12);
    f << "MODELO_RNA 1\nN " << RNA_N << " H " << RNA_H << " C " << RNA_C << " redes " << modelo.redes.size() << "\nmedia";
    for (double v : modelo.media) f << " " << v;
    f << "\ndesvio";
    for (double v : modelo.desvio) f << " " << v;
    f << "\n";
    for (const Rede& r : modelo.redes) {
        f << "rede";
        for (double v : r.p) f << " " << v;
        f << "\n";
    }
    return true;
}

ModeloRNA carregarRNA(const string& caminho) {
    ModeloRNA modelo;
    ifstream f(caminho);
    if (!f) return modelo;

    string cab, ver, rN, rH, rC, rR;
    int n = 0, h = 0, c = 0, nr = 0;
    f >> cab >> ver >> rN >> n >> rH >> h >> rC >> c >> rR >> nr;
    if (cab != "MODELO_RNA" || n != RNA_N || h != RNA_H || c != RNA_C || nr <= 0) return modelo;

    modelo.media.assign(N_DESC, 0.0);
    modelo.desvio.assign(N_DESC, 1.0);
    string rotulo;
    while (f >> rotulo) {
        if (rotulo == "media") for (int k = 0; k < N_DESC; k++) f >> modelo.media[k];
        else if (rotulo == "desvio") for (int k = 0; k < N_DESC; k++) f >> modelo.desvio[k];
        else if (rotulo == "rede") {
            Rede r;
            r.p.assign(RNA_P, 0.0);
            for (int i = 0; i < RNA_P; i++) f >> r.p[i];
            modelo.redes.push_back(r);
        }
    }
    modelo.valido = ((int)modelo.redes.size() == nr);
    return modelo;
}
