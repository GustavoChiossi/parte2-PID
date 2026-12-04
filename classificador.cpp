#include <iomanip>
#include <iostream>
#include <map>
#include <string>
#include <vector>

using namespace std;

struct Classificador {
    ModeloRNA rna;

    bool valido() const { return rna.valido; }
    string nome() const {
        return "RNA (MLP " + to_string(RNA_N) + "-" + to_string(RNA_H) + "-" + to_string(RNA_C)
             + ", comite de " + to_string(rna.redes.size()) + ")";
    }
    int classificar(const vector<double>& d, double* confianca = nullptr) const {
        return classificarRNA(rna, d, confianca);
    }
};

Classificador carregarClassificador(const string& caminhoRna) {
    Classificador c;
    c.rna = carregarRNA(caminhoRna);
    return c;
}

// analisa a imagem (parte 1, com segmentação por croma) e reconhece cada folha
Reconhecimento reconhecerImagem(ImagemRGB& imagem, int limiar, const Classificador& classificador) {
    Reconhecimento r;
    r.analise = analisarImagem(imagem, limiar, true);
    CorFundo fundo = estimarFundo(imagem, r.analise.folhas);

    for (int i = 0; i < (int)r.analise.folhas.size(); i++) {
        r.descritores.push_back(calcularDescritores(imagem, r.analise.folhas[i], fundo));
        double conf = 0;
        r.especies.push_back(classificador.classificar(r.descritores.back(), &conf));
        r.confianca.push_back(conf);
    }
    return r;
}

// avaliação

static long chaveDoGrupo(const Amostra& a, int i) {
    return a.grupo >= 0 ? a.grupo : 1000000L + i;
}

static void relatorio(const string& titulo, const vector<Amostra>& amostras, const vector<int>& previsto, bool porGrupo) {
    int n = (int)amostras.size();
    vector<vector<int>> conf(N_ESPECIES, vector<int>(N_ESPECIES, 0));
    int acertos = 0;
    for (int i = 0; i < n; i++) {
        int p = previsto[i] < 0 ? 0 : previsto[i];
        conf[amostras[i].especie][p]++;
        acertos += (previsto[i] == amostras[i].especie);
    }
    cout << "\n" << titulo << ": " << acertos << "/" << n << " (" << fixed << setprecision(1) << (100.0 * acertos / n) << "%)" << endl;
    imprimirConfusao(conf);

    // erros: resumidos por folha física quando há grupos
    if (porGrupo) {
        map<long, vector<int>> membros;
        for (int i = 0; i < n; i++) membros[chaveDoGrupo(amostras[i], i)].push_back(i);
        for (auto& par : membros) {
            map<int, int> erros;
            for (int i : par.second) if (previsto[i] != amostras[i].especie) erros[previsto[i]]++;
            if (erros.empty()) continue;
            cout << "  grupo " << par.first << " (" << NOMES_ESPECIES[amostras[par.second[0]].especie] << ", "
                 << par.second.size() << " folhas): errou como";
            for (auto& e : erros) cout << " " << (e.first >= 0 ? NOMES_ESPECIES[e.first] : "?") << " (" << e.second << ")";
            cout << endl;
        }
    } else {
        int mostradas = 0;
        for (int i = 0; i < n && mostradas < 30; i++) {
            if (previsto[i] == amostras[i].especie) continue;
            cout << "  " << amostras[i].arquivo << " folha " << amostras[i].indice << ": real "
                 << NOMES_ESPECIES[amostras[i].especie] << ", previsto " << (previsto[i] >= 0 ? NOMES_ESPECIES[previsto[i]] : "?") << endl;
            mostradas++;
        }
    }
}

// treina a RNA com todas as amostras (modelo_rna.txt) e avalia com leave-one-group-out
int treinarEAvaliar(const string& csv, const string& diretorio, const string& saidaRna, int limiar) {
    vector<Amostra> amostras = carregarAmostras(csv, diretorio, limiar);
    int n = (int)amostras.size();
    cout << n << " folhas rotuladas" << endl;
    if (n < 4) return 1;

    // grupos disponíveis? avisos que mudam a leitura do resultado
    bool temGrupos = false;
    for (const Amostra& a : amostras) if (a.grupo >= 0) temGrupos = true;

    if (temGrupos) {
        map<int, map<string, int>> porFoto;
        vector<set<int>> gruposDaEspecie(N_ESPECIES);
        for (const Amostra& a : amostras) {
            if (a.grupo < 0) continue;
            porFoto[a.grupo][a.arquivo]++;
            gruposDaEspecie[a.especie].insert(a.grupo);
        }
        for (auto& g : porFoto) {
            for (auto& f : g.second) {
                if (f.second > 1) {
                    cout << "Aviso: o grupo " << g.first << " tem " << f.second << " folhas da mesma foto (" << f.first
                         << "): duas folhas da mesma foto sao folhas fisicas diferentes; talvez dois grupos tenham sido unidos." << endl;
                    break;
                }
            }
        }
        for (int e = 0; e < N_ESPECIES; e++) {
            if (gruposDaEspecie[e].size() == 1) {
                cout << "Aviso: so ha 1 grupo de " << NOMES_ESPECIES[e]
                     << "; no teste por grupo essa especie nao tem exemplo no treino e sera errada por construcao." << endl;
            }
        }
    } else {
        cout << "Aviso: o CSV nao tem a coluna 'grupo'; o teste e folha a folha e fica OTIMISTA"
             << " (a mesma folha fisica, em outra foto, continua no treino). Use rotulos_grupos.csv." << endl;
    }

    ModeloRNA rna = treinarRNA(amostras);
    if (!rna.valido) { cout << "Falha ao treinar" << endl; return 1; }
    if (!salvarRNA(rna, saidaRna)) { cout << "Erro ao gravar o modelo" << endl; return 1; }

    vector<int> treinoRna(n);
    for (int i = 0; i < n; i++) treinoRna[i] = classificarRNA(rna, amostras[i].d);

    map<long, vector<int>> dobras;
    for (int i = 0; i < n; i++) dobras[chaveDoGrupo(amostras[i], i)].push_back(i);
    cout << "\nTeste " << (temGrupos ? "leave-one-GROUP-out" : "leave-one-out")
         << ": " << dobras.size() << " rodadas" << flush;

    vector<int> testeRna(n, -1);
    for (auto& dobra : dobras) {
        set<int> fora(dobra.second.begin(), dobra.second.end());
        vector<Amostra> treino;
        for (int j = 0; j < n; j++) if (!fora.count(j)) treino.push_back(amostras[j]);
        if (treino.size() < 2) continue;

        ModeloRNA parcial = treinarRNA(treino);
        for (int i : dobra.second) testeRna[i] = classificarRNA(parcial, amostras[i].d);
        cout << "." << flush;
    }
    cout << endl;

    cout << "\n=== nas proprias amostras de treino (otimista) ===";
    relatorio("RNA", amostras, treinoRna, false);
    cout << "\n=== teste " << (temGrupos ? "leave-one-GROUP-out" : "leave-one-out")
         << " (estimativa para folhas novas) ===";
    relatorio("RNA", amostras, testeRna, temGrupos);

    cout << "\nModelo gravado em " << saidaRna << endl;
    return 0;
}
