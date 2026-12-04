// classificador.cpp
// Liga as partes. Segmenta a imagem, calcula os descritores de cada folha e pede a espécie
// à rede neural. Também contém o modo --treinar, que treina a rede e estima a taxa de acerto
// com validação cruzada deixando um grupo (folha física) de fora por vez.
#include <iomanip>
#include <iostream>
#include <map>
//#include <set>
#include <string>
#include <vector>

using namespace std;

// classificador usado pelo programa (envolve o modelo da rede neural)
struct Classificador {
    ModeloRNA rna;
    // false se o modelo não foi encontrado/lido
    bool valido() const {
        return rna.valido;
    }
    // descrição mostrada no terminal, por exemplo "RNA (MLP 25-16-6, comite de 5)"
    string nome() const {
        return "RNA (MLP " + to_string(RNA_N) + "-" + to_string(RNA_H) + "-" + to_string(RNA_C)
             + ", comite de " + to_string(rna.redes.size()) + ")";
    }
    // espécie prevista para um vetor de descritores (-1 se não houver modelo)
    int classificar(const vector<double>& descritor, double* confianca = nullptr) const {
        return classificarRNA(rna, descritor, confianca);
    }
};

// carrega o modelo treinado do arquivo
Classificador carregarClassificador(const string& caminho_rna) {
    Classificador classificador;
    classificador.rna = carregarRNA(caminho_rna);
    return classificador;
}

// analisa a imagem (parte 1, com segmentação por croma) e reconhece cada folha
Reconhecimento reconhecerImagem(ImagemRGB& imagem, int limiar, const Classificador& classificador) {
    Reconhecimento reconhecimento;
    reconhecimento.analise = analisarImagem(imagem, limiar, true);
    CorFundo fundo = estimarFundo(imagem, reconhecimento.analise.folhas);

    for (int i = 0; i < (int)reconhecimento.analise.folhas.size(); i++) {
        reconhecimento.descritores.push_back(calcularDescritores(imagem, reconhecimento.analise.folhas[i], fundo));
        double confianca = 0;
        reconhecimento.especies.push_back(classificador.classificar(reconhecimento.descritores.back(), &confianca));
        reconhecimento.confianca.push_back(confianca);
    }
    return reconhecimento;
}

// chave da folha física de uma amostra; sem grupo, a amostra vira um grupo só dela
// (mesma regra de pesosPorGrupo em rna.cpp)
static long chaveDoGrupo(const Amostra& amostra, int indice) {
    return amostra.grupo >= 0 ? amostra.grupo : CHAVE_GRUPO_DESCONHECIDO + indice;
}

// imprime a taxa de acerto, a matriz de confusão e a lista de erros
// por_grupo = true resume os erros por folha física em vez de listar folha a folha
static void relatorio(const string& titulo, const vector<Amostra>& amostras, const vector<int>& previsto, bool por_grupo) {
    int total_amostras = (int)amostras.size();
    vector<vector<int>> matriz_confusao(N_ESPECIES, vector<int>(N_ESPECIES, 0));
    int acertos = 0;
    for (int i = 0; i < total_amostras; i++) {
        int coluna = previsto[i] < 0 ? 0 : previsto[i];  // sem previsão (-1) conta na primeira coluna
        matriz_confusao[amostras[i].especie][coluna]++;
        acertos += (previsto[i] == amostras[i].especie);
    }
    cout << "\n" << titulo << ": " << acertos << "/" << total_amostras << " (" << fixed << setprecision(1) << (100.0 * acertos / total_amostras) << "%)" << endl;
    imprimirConfusao(matriz_confusao);

    // erros resumidos por folha física quando há grupos
    if (por_grupo) {
        map<long, vector<int>> membros;
        for (int i = 0; i < total_amostras; i++) {
            membros[chaveDoGrupo(amostras[i], i)].push_back(i);
        }
        for (auto& par : membros) {
            map<int, int> erros;  // espécie prevista (errada) -> quantas vezes
            for (int i : par.second) {
                if (previsto[i] != amostras[i].especie) {
                    erros[previsto[i]]++;
                }
            }
            if (erros.empty()) {
                continue;
            }
            cout << "  grupo " << par.first << " (" << NOMES_ESPECIES[amostras[par.second[0]].especie] << ", "
                 << par.second.size() << " folhas): errou como";
            for (auto& erro : erros) {
                cout << " " << (erro.first >= 0 ? NOMES_ESPECIES[erro.first] : "?") << " (" << erro.second << ")";
            }
            cout << endl;
        }
    } else {
        // lista no máximo 30 folhas erradas
        int mostradas = 0;
        for (int i = 0; i < total_amostras && mostradas < 30; i++) {
            if (previsto[i] == amostras[i].especie) {
                continue;
            }
            cout << "  " << amostras[i].arquivo << " folha " << amostras[i].indice << ": real "
                 << NOMES_ESPECIES[amostras[i].especie] << ", previsto " << (previsto[i] >= 0 ? NOMES_ESPECIES[previsto[i]] : "?") << endl;
            mostradas++;
        }
    }
}

// treina a RNA com todas as amostras (modelo_rna.txt) e avalia com leave-one-group-out
// (para cada folha física, treina sem ela e testa nela, simulando uma folha nunca vista)
int treinarEAvaliar(const string& csv, const string& diretorio, const string& saida_rna, int limiar) {
    vector<Amostra> amostras = carregarAmostras(csv, diretorio, limiar);
    int total_amostras = (int)amostras.size();
    cout << total_amostras << " folhas rotuladas" << endl;
    if (total_amostras < 4) {
        return 1;
    }

    // grupos disponíveis?
    bool tem_grupos = false;
    for (const Amostra& amostra : amostras) {
        if (amostra.grupo >= 0) {
            tem_grupos = true;
        }
    }

    // verificações do CSV (grupos suspeitos e espécies com um grupo só)
    if (tem_grupos) {
        map<int, map<string, int>> por_foto;          // grupo -> (foto -> quantidade de folhas)
        vector<set<int>> grupos_da_especie(N_ESPECIES);
        for (const Amostra& amostra : amostras) {
            if (amostra.grupo < 0) {
                continue;
            }
            por_foto[amostra.grupo][amostra.arquivo]++;
            grupos_da_especie[amostra.especie].insert(amostra.grupo);
        }
        for (auto& grupo : por_foto) {
            for (auto& foto : grupo.second) {
                if (foto.second > 1) {
                    cout << "Aviso: o grupo " << grupo.first << " tem " << foto.second << " folhas da mesma foto (" << foto.first
                         << "): duas folhas da mesma foto sao folhas fisicas diferentes; talvez dois grupos tenham sido unidos." << endl;
                    break;
                }
            }
        }
        for (int e = 0; e < N_ESPECIES; e++) {
            if (grupos_da_especie[e].size() == 1) {
                cout << "Aviso: so ha 1 grupo de " << NOMES_ESPECIES[e]
                     << "; no teste por grupo essa especie nao tem exemplo no treino e sera errada por construcao." << endl;
            }
        }
    } else {
        cout << "Aviso: o CSV nao tem a coluna 'grupo'; o teste e folha a folha e fica OTIMISTA"
             << " (a mesma folha fisica, em outra foto, continua no treino). Use rotulos_grupos.csv." << endl;
    }

    // modelo final, treinado com todas as amostras
    ModeloRNA rna = treinarRNA(amostras);
    if (!rna.valido) {
        cout << "Falha ao treinar" << endl;
        return 1;
    }
    if (!salvarRNA(rna, saida_rna)) {
        cout << "Erro ao gravar o modelo" << endl;
        return 1;
    }

    // previsões nas próprias amostras de treino
    vector<int> treino_rna(total_amostras);
    for (int i = 0; i < total_amostras; i++) {
        treino_rna[i] = classificarRNA(rna, amostras[i].descritor);
    }

    // uma dobra (rodada) por folha física
    map<long, vector<int>> dobras;
    for (int i = 0; i < total_amostras; i++) {
        dobras[chaveDoGrupo(amostras[i], i)].push_back(i);
    }
    cout << "\nTeste " << (tem_grupos ? "leave-one-GROUP-out" : "leave-one-out")
         << ": " << dobras.size() << " rodadas" << flush;

    vector<int> teste_rna(total_amostras, -1);
    for (auto& dobra : dobras) {
        // treina sem as amostras da dobra e testa nelas
        set<int> fora(dobra.second.begin(), dobra.second.end());
        vector<Amostra> treino;
        for (int j = 0; j < total_amostras; j++) {
            if (!fora.count(j)) {
                treino.push_back(amostras[j]);
            }
        }
        if (treino.size() < 2) {
            continue;
        }

        ModeloRNA parcial = treinarRNA(treino);
        for (int i : dobra.second) {
            teste_rna[i] = classificarRNA(parcial, amostras[i].descritor);
        }
        cout << "." << flush;
    }
    cout << endl;

    cout << "\n=== nas proprias amostras de treino (otimista) ===";
    relatorio("RNA", amostras, treino_rna, false);
    cout << "\n=== teste " << (tem_grupos ? "leave-one-GROUP-out" : "leave-one-out")
         << " (estimativa para folhas novas) ===";
    relatorio("RNA", amostras, teste_rna, tem_grupos);

    cout << "\nModelo gravado em " << saida_rna << endl;
    return 0;
}
