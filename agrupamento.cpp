#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using namespace std;

const int AG_LADO_MINIATURA = 200; // lado da miniatura, em pixels
const int AG_FAIXA_TEXTO = 34; // faixa do texto
const int AG_MARGEM = 6;
const int AG_POR_LINHA = 7; // miniaturas por linha

// pesos de cada medida na distância
const double AG_PESO_ESCALARES = 1.0; // medidas escalares de forma
const double AG_PESO_PERFIL = 0.5; // faixas do perfil
const double AG_PESO_AREA = 2.0; // área relativa

// folha usada no agrupamento
struct FolhaAg {
    string arquivo;
    string etiqueta; // texto da miniatura
    int foto = 0; // posição da foto
    int indice = 0; // número da folha na foto
    vector<double> forma; // vetor de forma padronizado
    ImagemRGB miniatura;
};

// uma união de dois grupos
struct Fusao {
    int grupo_destino, grupo_origem; // a origem entra no destino
    double distancia;
};

// lê um csv em linhas de 3 campos
static vector<vector<string>> lerCsv(istream& entrada, bool aceitar_virgula) {
    vector<vector<string>> linhas;
    string linha;
    while (getline(entrada, linha)) {
        if (!linha.empty() && linha.back() == '\r') {
            linha.pop_back();
        }
        if (linha.empty() || linha[0] == '#') {
            continue;
        }
        if (aceitar_virgula) {
            replace(linha.begin(), linha.end(), ',', ';');
        }

        stringstream leitor(linha);
        vector<string> campos(3);
        for (string& campo : campos) {
            getline(leitor, campo, ';');
            // tira os espaços do campo
            size_t inicio = campo.find_first_not_of(" \t\r\n\v\f");
            size_t fim = campo.find_last_not_of(" \t\r\n\v\f");
            if (inicio == string::npos) {
                campo = "";
            } else {
                campo = campo.substr(inicio, fim - inicio + 1);
            }
        }
        linhas.push_back(campos);
    }
    return linhas;
}

// arquivos .bmp do diretorio, em ordem
static vector<string> listarBmps(const string& diretorio) {
    vector<string> nomes;
    for (auto& entrada : filesystem::directory_iterator(diretorio)) {
        string extensao = entrada.path().extension().string();
        for (size_t i = 0; i < extensao.size(); i++) {
            extensao[i] = (char)tolower((unsigned char)extensao[i]);
        }
        if (extensao == ".bmp") {
            nomes.push_back(entrada.path().filename().string());
        }
    }
    sort(nomes.begin(), nomes.end());
    return nomes;
}

// recorta a folha e a gira sempre na mesma orientação
static ImagemRGB miniaturaAlinhada(ImagemRGB& imagem, Folha& folha, int lado) {
    ImagemRGB saida;
    saida.largura = lado;
    saida.altura = lado;
    saida.dados.assign((size_t)lado * lado * 3, 255);

    vector<Ponto>& pixels = folha.pixels;
    int quantidade = (int)pixels.size();
    if (quantidade < 10) {
        return saida;
    }

    // centro e caixa envolvente
    double centro_x = 0, centro_y = 0;
    int x_minimo = pixels[0].x, x_maximo = pixels[0].x, y_minimo = pixels[0].y, y_maximo = pixels[0].y;
    for (int i = 0; i < quantidade; i++) {
        centro_x += pixels[i].x;
        centro_y += pixels[i].y;
        x_minimo = min(x_minimo, pixels[i].x);
        x_maximo = max(x_maximo, pixels[i].x);
        y_minimo = min(y_minimo, pixels[i].y);
        y_maximo = max(y_maximo, pixels[i].y);
    }
    centro_x /= quantidade;
    centro_y /= quantidade;

    // angulo do eixo principal
    double momento_xx = 0, momento_yy = 0, momento_xy = 0;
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

    // acha o lado mais fino
    double assimetria = 0;
    for (Ponto& ponto : pixels) {
        double coordenada_u = (ponto.x - centro_x) * cosseno + (ponto.y - centro_y) * seno;
        assimetria += coordenada_u * coordenada_u * coordenada_u;
    }
    double sinal = 1.0;
    if (assimetria < 0) {
        sinal = -1.0;
    }

    // limites da folha alinhada
    double u_minimo = 1e18, u_maximo = -1e18, v_minimo = 1e18, v_maximo = -1e18;
    for (Ponto& ponto : pixels) {
        double coordenada_u = ((ponto.x - centro_x) * cosseno + (ponto.y - centro_y) * seno) * sinal;
        double coordenada_v = -(ponto.x - centro_x) * seno + (ponto.y - centro_y) * cosseno;
        u_minimo = min(u_minimo, coordenada_u);
        u_maximo = max(u_maximo, coordenada_u);
        v_minimo = min(v_minimo, coordenada_v);
        v_maximo = max(v_maximo, coordenada_v);
    }
    double comprimento = u_maximo - u_minimo + 1;
    double largura = v_maximo - v_minimo + 1;
    double escala = (lado - 8.0) / max(comprimento, largura); // a folha ocupa a miniatura
    double u_centro = (u_minimo + u_maximo) / 2;
    double v_centro = (v_minimo + v_maximo) / 2;

    // mascara da folha
    int largura_caixa = x_maximo - x_minimo + 1;
    int altura_caixa = y_maximo - y_minimo + 1;
    vector<uint8_t> mascara((size_t)largura_caixa * altura_caixa, 0);
    for (int i = 0; i < quantidade; i++) {
        mascara[(size_t)(pixels[i].y - y_minimo) * largura_caixa + (pixels[i].x - x_minimo)] = 1;
    }

    // monta a miniatura com 3x3 amostras por pixel
    const int SUBAMOSTRAS = 3;
    for (int saida_y = 0; saida_y < lado; saida_y++) {
        for (int saida_x = 0; saida_x < lado; saida_x++) {
            int soma[3] = {0, 0, 0};
            for (int amostra_y = 0; amostra_y < SUBAMOSTRAS; amostra_y++) {
                for (int amostra_x = 0; amostra_x < SUBAMOSTRAS; amostra_x++) {
                    // posição na folha alinhada
                    double posicao_x = saida_x + (amostra_x + 0.5) / SUBAMOSTRAS;
                    double posicao_y = saida_y + (amostra_y + 0.5) / SUBAMOSTRAS;
                    double coordenada_u = (posicao_x - lado / 2.0) / escala + u_centro;
                    double coordenada_v = (posicao_y - lado / 2.0) / escala + v_centro;
                    // volta para a posição na foto
                    double u_espelhado = coordenada_u * sinal;
                    double deslocamento_x = u_espelhado * cosseno - coordenada_v * seno;
                    double deslocamento_y = u_espelhado * seno + coordenada_v * cosseno;
                    int origem_x = (int)lround(centro_x + deslocamento_x);
                    int origem_y = (int)lround(centro_y + deslocamento_y);
                    bool dentro = origem_x >= x_minimo && origem_x <= x_maximo && origem_y >= y_minimo && origem_y <= y_maximo && mascara[(size_t)(origem_y - y_minimo) * largura_caixa + (origem_x - x_minimo)];
                    // fora da folha é branco
                    if (dentro) {
                        uint8_t* pixel = imagem.pixel(origem_x, origem_y);
                        soma[0] += pixel[0];
                        soma[1] += pixel[1];
                        soma[2] += pixel[2];
                    } else {
                        soma[0] += 255;
                        soma[1] += 255;
                        soma[2] += 255;
                    }
                }
            }
            uint8_t* pixel_saida = saida.pixel(saida_x, saida_y);
            for (int k = 0; k < 3; k++) {
                pixel_saida[k] = (uint8_t)(soma[k] / (SUBAMOSTRAS * SUBAMOSTRAS));
            }
        }
    }
    return saida;
}

// segmenta as fotos e guarda forma e miniatura de cada folha
static void coletarFolhas(const string& diretorio, int limiar_segmentacao, vector<string>& fotos, vector<FolhaAg>& folhas) {
    fotos = listarBmps(diretorio);

    for (int f = 0; f < (int)fotos.size(); f++) {
        ImagemRGB imagem;
        if (!abrirImagem(diretorio + "/" + fotos[f], imagem)) {
            cout << "Erro abertura imagem " << diretorio << "/" << fotos[f] << endl;
            continue;
        }

        // segmenta a foto e estima o fundo
        ResultadoAnalise analise = analisarImagem(imagem, limiar_segmentacao, true);
        CorFundo fundo = estimarFundo(imagem, analise.folhas);

        // final do nome da foto, para a etiqueta
        string final_nome = filesystem::path(fotos[f]).stem().string();
        if (final_nome.size() > 6) {
            final_nome = final_nome.substr(final_nome.size() - 6);
        }
        for (size_t i = 0; i < final_nome.size(); i++) {
            final_nome[i] = (char)toupper((unsigned char)final_nome[i]);
        }

        for (int i = 0; i < (int)analise.folhas.size(); i++) {
            Folha& folha = analise.folhas[i];
            vector<double> descritor = calcularDescritores(imagem, folha, fundo);

            // dados da folha usados no agrupamento
            FolhaAg folha_agrupamento;
            folha_agrupamento.arquivo = fotos[f];
            folha_agrupamento.foto = f;
            folha_agrupamento.indice = i + 1;
            folha_agrupamento.etiqueta = final_nome + " L" + to_string(i + 1);

            // medidas de forma + area relativa
            folha_agrupamento.forma.assign(descritor.begin(), descritor.begin() + 6 + NB_PERFIL);
            double area_relativa = (double)folha.pixels.size() / ((double)imagem.largura * imagem.altura);
            folha_agrupamento.forma.push_back(log(max(area_relativa, 1e-9)));

            folha_agrupamento.miniatura = miniaturaAlinhada(imagem, folha, AG_LADO_MINIATURA);
            folhas.push_back(move(folha_agrupamento));
        }
    }
}

// padroniza as medidas e devolve os pesos
static vector<double> padronizarForma(vector<FolhaAg>& folhas) {
    int quantidade = (int)folhas.size();
    int quantidade_medidas = (int)folhas[0].forma.size();
    vector<double> pesos(quantidade_medidas);

    for (int k = 0; k < quantidade_medidas; k++) {
        double media = 0;
        for (int i = 0; i < quantidade; i++) {
            media += folhas[i].forma[k];
        }
        media /= quantidade;
        double variancia = 0;
        for (int i = 0; i < quantidade; i++) {
            variancia += (folhas[i].forma[k] - media) * (folhas[i].forma[k] - media);
        }
        double desvio = sqrt(variancia / quantidade) + 1e-9;
        for (int i = 0; i < quantidade; i++) {
            folhas[i].forma[k] = (folhas[i].forma[k] - media) / desvio;
        }

        // escalares, perfil e área
        if (k < 6) {
            pesos[k] = AG_PESO_ESCALARES;
        } else if (k < 6 + NB_PERFIL) {
            pesos[k] = AG_PESO_PERFIL;
        } else {
            pesos[k] = AG_PESO_AREA;
        }
    }
    return pesos;
}

// distancia ponderada entre duas folhas
static double distanciaForma(const FolhaAg& folha_a, const FolhaAg& folha_b, const vector<double>& pesos) {
    double soma = 0, total = 0;
    for (int k = 0; k < (int)pesos.size(); k++) {
        double diferenca = folha_a.forma[k] - folha_b.forma[k];
        soma += pesos[k] * diferenca * diferenca;
        total += pesos[k];
    }
    if (total <= 0) {
        return 0;
    }
    return sqrt(soma / total);
}

// agrupamento hierarquico
// folhas da mesma foto nunca se juntam
static vector<Fusao> agruparHierarquico(const vector<vector<double>>& distancias_iniciais, const vector<int>& foto_de) {
    int quantidade = (int)distancias_iniciais.size();
    vector<vector<double>> distancias = distancias_iniciais;
    // pares da mesma foto
    vector<vector<char>> bloqueado(quantidade, vector<char>(quantidade, 0));
    for (int i = 0; i < quantidade; i++) {
        for (int j = i + 1; j < quantidade; j++) {
            if (foto_de[i] == foto_de[j]) {
                bloqueado[i][j] = bloqueado[j][i] = 1;
            }
        }
    }

    // no começo cada folha é um grupo
    vector<int> tamanho(quantidade, 1);
    vector<char> ativo(quantidade, 1);
    vector<Fusao> fusoes;

    while (true) {
        // par de grupos mais proximo
        int melhor_i = -1, melhor_j = -1;
        double melhor = 1e300;
        for (int i = 0; i < quantidade; i++) {
            if (!ativo[i]) {
                continue;
            }
            for (int j = i + 1; j < quantidade; j++) {
                if (!ativo[j] || bloqueado[i][j]) {
                    continue;
                }
                if (distancias[i][j] < melhor) {
                    melhor = distancias[i][j];
                    melhor_i = i;
                    melhor_j = j;
                }
            }
        }
        if (melhor_i < 0) {
            break; // restam apenas pares bloqueados
        }

        // registra a união dos dois grupos
        fusoes.push_back({melhor_i, melhor_j, melhor});

        // distancia média do novo grupo
        for (int k = 0; k < quantidade; k++) {
            if (!ativo[k] || k == melhor_i || k == melhor_j) {
                continue;
            }
            double novo = (tamanho[melhor_i] * distancias[melhor_i][k] + tamanho[melhor_j] * distancias[melhor_j][k]) / (tamanho[melhor_i] + tamanho[melhor_j]);
            distancias[melhor_i][k] = distancias[k][melhor_i] = novo;
            char bloqueia = bloqueado[melhor_i][k] || bloqueado[melhor_j][k];
            bloqueado[melhor_i][k] = bloqueado[k][melhor_i] = bloqueia;
        }
        // o grupo melhor_j passa a fazer parte do melhor_i
        tamanho[melhor_i] += tamanho[melhor_j];
        ativo[melhor_j] = 0;
    }
    return fusoes;
}

// escolhe o corte no maior salto de distância
static double escolherLimiarAutomatico(const vector<Fusao>& fusoes, int quantidade_folhas) {
    int total_fusoes = (int)fusoes.size();
    if (total_fusoes == 0) {
        return 0;
    }
    if (total_fusoes == 1) {
        return fusoes[0].distancia;
    }

    int escolhido = -1;
    double melhor_razao = 0;
    for (int m = 0; m + 1 < total_fusoes; m++) {
        int restantes = quantidade_folhas - m - 1;
        if (restantes > quantidade_folhas / 2) {
            continue;
        }
        double razao = fusoes[m + 1].distancia / (fusoes[m].distancia + 0.05);
        if (razao > melhor_razao) {
            melhor_razao = razao;
            escolhido = m;
        }
    }
    if (escolhido < 0) {
        escolhido = total_fusoes / 2;
    }
    // meio do salto escolhido
    return (fusoes[escolhido].distancia + fusoes[escolhido + 1].distancia) / 2;
}

// aplica as uniões até o limiar e devolve os grupos
static vector<vector<int>> cortarGrupos(const vector<Fusao>& fusoes, int quantidade_folhas, double limiar) {
    vector<vector<int>> membros(quantidade_folhas);
    for (int i = 0; i < quantidade_folhas; i++) {
        membros[i] = {i};
    }

    for (const Fusao& fusao : fusoes) {
        if (fusao.distancia > limiar) {
            break; // distancias em ordem crescente
        }
        membros[fusao.grupo_destino].insert(membros[fusao.grupo_destino].end(), membros[fusao.grupo_origem].begin(), membros[fusao.grupo_origem].end());
        membros[fusao.grupo_origem].clear();
    }

    vector<vector<int>> grupos;
    for (vector<int>& grupo : membros) {
        if (grupo.empty()) {
            continue;
        }
        sort(grupo.begin(), grupo.end());
        grupos.push_back(grupo);
    }
    stable_sort(grupos.begin(), grupos.end(), [](const vector<int>& grupo_a, const vector<int>& grupo_b) {
        return grupo_a.size() > grupo_b.size();
    });
    return grupos;
}

// monta a folha de contato do grupo
static bool salvarFolhaDeContato(vector<FolhaAg>& folhas, const vector<int>& membros, const string& caminho) {
    int quantidade = (int)membros.size();
    int colunas = min(quantidade, AG_POR_LINHA);
    int linhas = (quantidade + AG_POR_LINHA - 1) / AG_POR_LINHA;
    int largura_celula = AG_LADO_MINIATURA + AG_MARGEM;
    int altura_celula = AG_LADO_MINIATURA + AG_FAIXA_TEXTO + AG_MARGEM;

    // imagem cinza com espaço para todas as miniaturas
    ImagemRGB contato;
    contato.largura = colunas * largura_celula + AG_MARGEM;
    contato.altura = linhas * altura_celula + AG_MARGEM;
    contato.dados.assign((size_t)contato.largura * contato.altura * 3, 90);

    static const uint8_t amarelo[3] = {255, 235, 0};

    for (int i = 0; i < quantidade; i++) {
        FolhaAg& folha = folhas[membros[i]];
        // canto da célula
        int canto_x = AG_MARGEM + (i % AG_POR_LINHA) * largura_celula;
        int canto_y = AG_MARGEM + (i / AG_POR_LINHA) * altura_celula;

        // copia a miniatura e pinta a faixa do texto embaixo dela
        for (int y = 0; y < AG_LADO_MINIATURA + AG_FAIXA_TEXTO; y++) {
            for (int x = 0; x < AG_LADO_MINIATURA; x++) {
                uint8_t* destino = contato.pixel(canto_x + x, canto_y + y);
                if (y < AG_LADO_MINIATURA) {
                    copy_n(folha.miniatura.pixel(x, y), 3, destino);
                } else {
                    fill_n(destino, 3, 50);   // faixa do texto
                }
            }
        }
        escreverTexto(contato, folha.etiqueta, canto_x + AG_LADO_MINIATURA / 2, canto_y + AG_LADO_MINIATURA + AG_FAIXA_TEXTO / 2, 3, amarelo);
    }
    return salvarImagem(caminho, contato);
}

// modo --agrupar, gera os grupos e as folhas de contato
int agruparFolhas(const string& diretorio, int limiar_segmentacao, double limiar_distancia) {
    if (!filesystem::exists(diretorio)) {
        cout << "Diretorio '" << diretorio << "' nao encontrado" << endl;
        return 1;
    }
    filesystem::create_directories("saida");

    // le todas as fotos e guarda cada folha
    vector<string> fotos;
    vector<FolhaAg> folhas;
    coletarFolhas(diretorio, limiar_segmentacao, fotos, folhas);

    int quantidade = (int)folhas.size();
    if (quantidade < 2) {
        cout << "Folhas insuficientes para agrupar (" << quantidade << ")" << endl;
        return 1;
    }

    vector<double> pesos = padronizarForma(folhas);

    // distancias entre todas as folhas
    vector<vector<double>> distancias_iniciais(quantidade, vector<double>(quantidade, 0.0));
    vector<int> foto_de(quantidade);
    for (int i = 0; i < quantidade; i++) {
        foto_de[i] = folhas[i].foto;
        for (int j = i + 1; j < quantidade; j++) {
            distancias_iniciais[i][j] = distancias_iniciais[j][i] = distanciaForma(folhas[i], folhas[j], pesos);
        }
    }

    // agrupa e escolhe onde cortar
    vector<Fusao> fusoes = agruparHierarquico(distancias_iniciais, foto_de);

    double limiar = limiar_distancia;
    if (limiar_distancia <= 0) {
        limiar = escolherLimiarAutomatico(fusoes, quantidade);
    }

    vector<vector<int>> grupos = cortarGrupos(fusoes, quantidade, limiar);
    int total_grupos = (int)grupos.size();

    // grupo de cada folha
    vector<int> grupo_de(quantidade, 0);
    for (int g = 0; g < total_grupos; g++) {
        for (int i : grupos[g]) {
            grupo_de[i] = g + 1;
        }
    }

    // bloco para fechar o arquivo logo
    {
        ofstream arquivo_grupos("saida/grupos.csv");
        arquivo_grupos << "arquivo;indice;grupo\n";
        for (int i = 0; i < quantidade; i++) {
            arquivo_grupos << folhas[i].arquivo << ";" << folhas[i].indice << ";" << grupo_de[i] << "\n";
        }
    }

    // um grupo por linha e uma folha de contato por grupo
    ofstream arquivo_especies("saida/especies_grupos.csv");
    arquivo_especies << "# Preencha a coluna 'especie' de cada grupo (Folhado, Araca, Quaresmeira, Pessegueiro, Coleus, Uva do mato).\n";
    arquivo_especies << "# Confira em saida/grupo_NN.bmp: cada miniatura e a MESMA folha numa foto (texto = fim do nome da foto + L + numero da folha).\n";
    arquivo_especies << "# diametro = maior distancia entre duas folhas do grupo (grande = grupo suspeito).\n";
    arquivo_especies << "grupo;especie;n_folhas;n_fotos;diametro\n";

    for (int g = 0; g < total_grupos; g++) {
        vector<int>& membros = grupos[g];

        // fotos do grupo e maior distancia entre suas folhas
        set<int> fotos_do_grupo;
        double diametro = 0;
        for (size_t a = 0; a < membros.size(); a++) {
            fotos_do_grupo.insert(folhas[membros[a]].foto);
            for (size_t b = a + 1; b < membros.size(); b++) {
                diametro = max(diametro, distancias_iniciais[membros[a]][membros[b]]);
            }
        }

        ostringstream texto_diametro;
        texto_diametro << fixed << setprecision(3) << diametro;
        arquivo_especies << (g + 1) << ";;" << membros.size() << ";" << fotos_do_grupo.size() << ";" << texto_diametro.str() << "\n";
        // nome com 2 dígitos
        string numero = to_string(g + 1);
        if (numero.size() < 2) {
            numero = "0" + numero;
        }
        string caminho = "saida/grupo_" + numero + ".bmp";
        if (!salvarFolhaDeContato(folhas, membros, caminho)) {
            cout << "Erro salvamento de imagem " << caminho << endl;
        }
    }

    cout << total_grupos << " grupos gerados em saida/" << endl;
    return 0;
}

// modo --aplicar-grupos, gera rotulos_grupos.csv
int aplicarEspeciesDosGrupos(const string& csv_grupos, const string& csv_especies, const string& saida) {
    ifstream arquivo_especies(csv_especies);
    if (!arquivo_especies) {
        cout << "Nao foi possivel abrir " << csv_especies << endl;
        return 1;
    }

    // espécie de cada grupo
    map<int, int> especie_por_grupo;
    for (const vector<string>& campos : lerCsv(arquivo_especies, true)) {
        if (!soDigitos(campos[0])) {
            continue; // cabeçalho
        }
        int grupo = atoi(campos[0].c_str());
        int especie = indiceEspecie(campos[1]);
        if (especie >= 0) {
            especie_por_grupo[grupo] = especie;
        }
    }

    ifstream arquivo_grupos(csv_grupos);
    if (!arquivo_grupos) {
        cout << "Nao foi possivel abrir " << csv_grupos << " (rode ./main --agrupar antes)" << endl;
        return 1;
    }

    // grava o novo csv de rotulos
    ofstream arquivo_saida(saida);
    arquivo_saida << "# gerado por --aplicar-grupos: arquivo;indice;especie;grupo\n";
    arquivo_saida << "arquivo;indice;especie;grupo\n";

    // cada folha recebe a espécie do grupo
    int escritas = 0;
    for (const vector<string>& campos : lerCsv(arquivo_grupos, false)) {
        const string& arquivo = campos[0];
        const string& indice = campos[1];
        const string& grupo_texto = campos[2];
        if (!soDigitos(indice) || !soDigitos(grupo_texto)) {
            continue; // cabeçalho
        }

        int grupo = atoi(grupo_texto.c_str());
        auto encontrado = especie_por_grupo.find(grupo);
        if (encontrado == especie_por_grupo.end()) {
            continue;
        }

        arquivo_saida << arquivo << ";" << indice << ";" << NOMES_ESPECIES[encontrado->second] << ";" << grupo << "\n";
        escritas++;
    }

    cout << escritas << " folhas rotuladas em " << especie_por_grupo.size() << " grupos -> " << saida << endl;
    if (escritas == 0) {
        return 1;
    }
    return 0;
}
