// agrupamento.cpp
// Ferramenta de rotulagem. A mesma folha física aparece em várias fotos; este arquivo junta as
// folhas de formato parecido em grupos (agrupamento hierárquico) para que a espécie seja informada
// uma vez por grupo, e não foto a foto. Gera as folhas de contato saida/grupo_NN.bmp e os CSVs.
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

const int AG_LADO_MINIATURA = 200;    // lado da miniatura de cada folha, em pixels
const int AG_FAIXA_TEXTO = 34;        // faixa com o texto abaixo da miniatura
const int AG_MARGEM = 6;
const int AG_POR_LINHA = 7;           // miniaturas por linha na folha de contato

// pesos de cada parte do vetor de forma na distancia entre duas folhas
const double AG_PESO_ESCALARES = 1.0; // aspecto, extensao, solidez, circularidade, rugosidade, assimetria
const double AG_PESO_PERFIL = 0.5;    // cada uma das 10 faixas do perfil de largura
const double AG_PESO_AREA = 2.0;      // log da area relativa (ponha 0 se a distancia da camera variar entre fotos)

// uma folha encontrada em alguma foto, com o que o agrupamento precisa dela
struct FolhaAg {
    string arquivo;
    string etiqueta;         // texto da miniatura, com os ultimos 6 caracteres do nome + " L" + numero da folha
    int foto = 0;            // posicao da foto na ordem alfabetica
    int indice = 0;          // numero da folha na foto (1..n), o mesmo desenhado em saida/*_fronteira.bmp
    vector<double> forma;    // vetor de forma (padronizado em padronizarForma)
    ImagemRGB miniatura;
};

// uma união do agrupamento hierárquico
struct Fusao {
    int grupo_destino, grupo_origem; // o grupo origem passa para dentro do grupo destino
    double distancia;
};

// verdadeiro se o texto não é vazio e tem só dígitos
static bool soDigitos(const string& texto) {
    return !texto.empty() && texto.find_first_not_of("0123456789") == string::npos;
}

// le um CSV separado por ';' e devolve as linhas ja divididas em 3 campos sem espacos
// (linhas vazias ou iniciadas por '#' sao ignoradas)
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
            // tira espaços do início e do fim do campo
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

// nomes dos arquivos .bmp do diretório, em ordem alfabética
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

// Recorta a folha, tira o fundo (branco) e gira para que o eixo principal fique
// na horizontal, com o lado mais fino sempre do mesmo lado (mesma convencao de descritores.cpp)
// assim a mesma folha aparece com a mesma orientacao nas fotos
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

    // centroide e caixa envolvente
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

    // ângulo do eixo principal (momentos de segunda ordem)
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

    // projeta nos eixos principais (u = maior, v = menor) para achar o lado mais fino
    double assimetria = 0;
    for (Ponto& ponto : pixels) {
        double coordenada_u = (ponto.x - centro_x) * cosseno + (ponto.y - centro_y) * seno;
        assimetria += coordenada_u * coordenada_u * coordenada_u;
    }
    double sinal = 1.0;
    if (assimetria < 0) {
        sinal = -1.0;
    }

    // limites da folha ja alinhada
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
    double escala = (lado - 8.0) / max(comprimento, largura);  // a folha ocupa a miniatura (4 px de margem)
    double u_centro = (u_minimo + u_maximo) / 2;
    double v_centro = (v_minimo + v_maximo) / 2;

    // mascara da folha dentro da caixa envolvente
    int largura_caixa = x_maximo - x_minimo + 1;
    int altura_caixa = y_maximo - y_minimo + 1;
    vector<uint8_t> mascara((size_t)largura_caixa * altura_caixa, 0);
    for (int i = 0; i < quantidade; i++) {
        mascara[(size_t)(pixels[i].y - y_minimo) * largura_caixa + (pixels[i].x - x_minimo)] = 1;
    }

    // mapeamento inverso com 3x3 amostras por pixel de saida (suaviza a reducao),
    // para cada pixel da miniatura, calcula de qual pixel da foto ele vem
    const int SUBAMOSTRAS = 3;
    for (int saida_y = 0; saida_y < lado; saida_y++) {
        for (int saida_x = 0; saida_x < lado; saida_x++) {
            int soma[3] = {0, 0, 0};
            for (int amostra_y = 0; amostra_y < SUBAMOSTRAS; amostra_y++) {
                for (int amostra_x = 0; amostra_x < SUBAMOSTRAS; amostra_x++) {
                    // posição (u, v) do ponto de amostragem na folha alinhada
                    double posicao_x = saida_x + (amostra_x + 0.5) / SUBAMOSTRAS;
                    double posicao_y = saida_y + (amostra_y + 0.5) / SUBAMOSTRAS;
                    double coordenada_u = (posicao_x - lado / 2.0) / escala + u_centro;
                    double coordenada_v = (posicao_y - lado / 2.0) / escala + v_centro;
                    // rotação inversa, volta para as coordenadas (x, y) da foto
                    double u_espelhado = coordenada_u * sinal;
                    double deslocamento_x = u_espelhado * cosseno - coordenada_v * seno;
                    double deslocamento_y = u_espelhado * seno + coordenada_v * cosseno;
                    int origem_x = (int)lround(centro_x + deslocamento_x);
                    int origem_y = (int)lround(centro_y + deslocamento_y);
                    bool dentro = origem_x >= x_minimo && origem_x <= x_maximo && origem_y >= y_minimo && origem_y <= y_maximo
                                  && mascara[(size_t)(origem_y - y_minimo) * largura_caixa + (origem_x - x_minimo)];
                    // fora da folha conta como branco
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

// segmenta cada foto, descreve cada folha e guarda a miniatura (a foto em si e
// descartada em seguida, para economizar memoria)
static void coletarFolhas(const string& diretorio, int limiar_segmentacao,
                          vector<string>& fotos, vector<FolhaAg>& folhas) {
    fotos = listarBmps(diretorio);

    for (int f = 0; f < (int)fotos.size(); f++) {
        ImagemRGB imagem;
        if (!abrirImagem(diretorio + "/" + fotos[f], imagem)) {
            cout << "Erro abertura imagem " << diretorio << "/" << fotos[f] << endl;
            continue;
        }

        ResultadoAnalise analise = analisarImagem(imagem, limiar_segmentacao, true);
        CorFundo fundo = estimarFundo(imagem, analise.folhas);

        // últimos 6 caracteres do nome da foto, em maiúsculas (usados na etiqueta)
        string nome_sem_extensao = filesystem::path(fotos[f]).stem().string();
        string final_nome = nome_sem_extensao;
        if (final_nome.size() > 6) {
            final_nome = final_nome.substr(final_nome.size() - 6);
        }
        for (size_t i = 0; i < final_nome.size(); i++) {
            final_nome[i] = (char)toupper((unsigned char)final_nome[i]);
        }

        for (int i = 0; i < (int)analise.folhas.size(); i++) {
            Folha& folha = analise.folhas[i];
            vector<double> descritor = calcularDescritores(imagem, folha, fundo);

            FolhaAg folha_agrupamento;
            folha_agrupamento.arquivo = fotos[f];
            folha_agrupamento.foto = f;
            folha_agrupamento.indice = i + 1;
            folha_agrupamento.etiqueta = final_nome + " L" + to_string(i + 1);

            // so as medidas de forma (sem cor), mais o tamanho relativo da folha
            folha_agrupamento.forma.assign(descritor.begin(), descritor.begin() + 6 + NB_PERFIL);
            double area_relativa = (double)folha.pixels.size() / ((double)imagem.largura * imagem.altura);
            folha_agrupamento.forma.push_back(log(max(area_relativa, 1e-9)));

            folha_agrupamento.miniatura = miniaturaAlinhada(imagem, folha, AG_LADO_MINIATURA);
            folhas.push_back(move(folha_agrupamento));
        }
    }
}

// padroniza cada medida (media 0, desvio 1) e devolve o peso de cada uma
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

        // posições 0..5 = escalares, 6..15 = perfil, 16 = área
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

// distância euclidiana ponderada entre os vetores de forma de duas folhas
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

// une sempre os dois grupos mais proximos (distancia media entre suas folhas)
// folhas da mesma foto nunca ficam juntas. Devolve as unioes em ordem de distancia
static vector<Fusao> agruparHierarquico(const vector<vector<double>>& distancias_iniciais, const vector<int>& foto_de) {
    int quantidade = (int)distancias_iniciais.size();
    vector<vector<double>> distancias = distancias_iniciais;
    // pares que não podem ser unidos (têm folhas da mesma foto)
    vector<vector<char>> bloqueado(quantidade, vector<char>(quantidade, 0));
    for (int i = 0; i < quantidade; i++) {
        for (int j = i + 1; j < quantidade; j++) {
            if (foto_de[i] == foto_de[j]) {
                bloqueado[i][j] = bloqueado[j][i] = 1;
            }
        }
    }

    vector<int> tamanho(quantidade, 1);
    vector<char> ativo(quantidade, 1);
    vector<Fusao> fusoes;

    while (true) {
        // procura o par de grupos ativos mais próximo que não esteja bloqueado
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
            break; // so restam pares bloqueados
        }

        fusoes.push_back({melhor_i, melhor_j, melhor});

        // distância do novo grupo aos demais = média ponderada pelos tamanhos
        for (int k = 0; k < quantidade; k++) {
            if (!ativo[k] || k == melhor_i || k == melhor_j) {
                continue;
            }
            double novo = (tamanho[melhor_i] * distancias[melhor_i][k] + tamanho[melhor_j] * distancias[melhor_j][k]) / (tamanho[melhor_i] + tamanho[melhor_j]);
            distancias[melhor_i][k] = distancias[k][melhor_i] = novo;
            char bloqueia = bloqueado[melhor_i][k] || bloqueado[melhor_j][k];
            bloqueado[melhor_i][k] = bloqueado[k][melhor_i] = bloqueia;
        }
        tamanho[melhor_i] += tamanho[melhor_j];
        ativo[melhor_j] = 0;
    }
    return fusoes;
}

// corta no maior salto de distancia entre unioes seguidas; antes dele estao as
// repeticoes da mesma folha, depois as folhas diferentes. Sobra no maximo n/2 grupos.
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
    // limiar no meio do salto escolhido
    return (fusoes[escolhido].distancia + fusoes[escolhido + 1].distancia) / 2;
}

// aplica as fusoes ate o limiar e devolve os grupos, do maior para o menor
static vector<vector<int>> cortarGrupos(const vector<Fusao>& fusoes, int quantidade_folhas, double limiar) {
    vector<vector<int>> membros(quantidade_folhas);
    for (int i = 0; i < quantidade_folhas; i++) {
        membros[i] = {i};
    }

    for (const Fusao& fusao : fusoes) {
        if (fusao.distancia > limiar) {
            break;   // as distancias estao em ordem crescente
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

// monta uma imagem com as miniaturas de um grupo lado a lado (7 por linha), cada uma com sua etiqueta
static bool salvarFolhaDeContato(vector<FolhaAg>& folhas, const vector<int>& membros, const string& caminho) {
    int quantidade = (int)membros.size();
    int colunas = min(quantidade, AG_POR_LINHA);
    int linhas = (quantidade + AG_POR_LINHA - 1) / AG_POR_LINHA;
    int largura_celula = AG_LADO_MINIATURA + AG_MARGEM;
    int altura_celula = AG_LADO_MINIATURA + AG_FAIXA_TEXTO + AG_MARGEM;

    ImagemRGB contato;
    contato.largura = colunas * largura_celula + AG_MARGEM;
    contato.altura = linhas * altura_celula + AG_MARGEM;
    contato.dados.assign((size_t)contato.largura * contato.altura * 3, 90);

    static const uint8_t amarelo[3] = {255, 235, 0};

    for (int i = 0; i < quantidade; i++) {
        FolhaAg& folha = folhas[membros[i]];
        // canto superior esquerdo da célula i
        int canto_x = AG_MARGEM + (i % AG_POR_LINHA) * largura_celula;
        int canto_y = AG_MARGEM + (i / AG_POR_LINHA) * altura_celula;

        for (int y = 0; y < AG_LADO_MINIATURA + AG_FAIXA_TEXTO; y++) {
            for (int x = 0; x < AG_LADO_MINIATURA; x++) {
                uint8_t* destino = contato.pixel(canto_x + x, canto_y + y);
                if (y < AG_LADO_MINIATURA) {
                    copy_n(folha.miniatura.pixel(x, y), 3, destino);
                } else {
                    fill_n(destino, 3, 50);   // faixa escura do texto
                }
            }
        }
        escreverTexto(contato, folha.etiqueta, canto_x + AG_LADO_MINIATURA / 2, canto_y + AG_LADO_MINIATURA + AG_FAIXA_TEXTO / 2, 3, amarelo);
    }
    return salvarImagem(caminho, contato);
}

// Junta as folhas de formato parecido, para a especie ser informada uma vez por grupo
// limiar_distancia define o quao diferentes as folhas de um grupo podem ser (0 = automatico)
// (modo --agrupar)
int agruparFolhas(const string& diretorio, int limiar_segmentacao, double limiar_distancia) {
    if (!filesystem::exists(diretorio)) {
        cout << "Diretorio '" << diretorio << "' nao encontrado" << endl;
        return 1;
    }
    filesystem::create_directories("saida");

    vector<string> fotos;
    vector<FolhaAg> folhas;
    coletarFolhas(diretorio, limiar_segmentacao, fotos, folhas);

    int quantidade = (int)folhas.size();
    if (quantidade < 2) {
        cout << "Folhas insuficientes para agrupar (" << quantidade << ")" << endl;
        return 1;
    }

    vector<double> pesos = padronizarForma(folhas);

    // matriz de distâncias entre todas as folhas
    vector<vector<double>> distancias_iniciais(quantidade, vector<double>(quantidade, 0.0));
    vector<int> foto_de(quantidade);
    for (int i = 0; i < quantidade; i++) {
        foto_de[i] = folhas[i].foto;
        for (int j = i + 1; j < quantidade; j++) {
            distancias_iniciais[i][j] = distancias_iniciais[j][i] = distanciaForma(folhas[i], folhas[j], pesos);
        }
    }

    vector<Fusao> fusoes = agruparHierarquico(distancias_iniciais, foto_de);

    double limiar = limiar_distancia;
    if (limiar_distancia <= 0) {
        limiar = escolherLimiarAutomatico(fusoes, quantidade);
    }

    vector<vector<int>> grupos = cortarGrupos(fusoes, quantidade, limiar);
    int total_grupos = (int)grupos.size();

    // número do grupo (1..total_grupos) de cada folha
    vector<int> grupo_de(quantidade, 0);
    for (int g = 0; g < total_grupos; g++) {
        for (int i : grupos[g]) {
            grupo_de[i] = g + 1;
        }
    }

    // bloco próprio para que o arquivo seja fechado (gravado) logo ao final
    {
        ofstream arquivo_grupos("saida/grupos.csv");
        arquivo_grupos << "arquivo;indice;grupo\n";
        for (int i = 0; i < quantidade; i++) {
            arquivo_grupos << folhas[i].arquivo << ";" << folhas[i].indice << ";" << grupo_de[i] << "\n";
        }
    }

    // um grupo por linha (especie em branco) e uma folha de contato por grupo
    ofstream arquivo_especies("saida/especies_grupos.csv");
    arquivo_especies << "# Preencha a coluna 'especie' de cada grupo (Folhado, Araca, Quaresmeira, Pessegueiro, Coleus, Uva do mato).\n";
    arquivo_especies << "# Confira em saida/grupo_NN.bmp: cada miniatura e a MESMA folha numa foto (texto = fim do nome da foto + L + numero da folha).\n";
    arquivo_especies << "# diametro = maior distancia entre duas folhas do grupo (grande = grupo suspeito).\n";
    arquivo_especies << "grupo;especie;n_folhas;n_fotos;diametro\n";

    for (int g = 0; g < total_grupos; g++) {
        vector<int>& membros = grupos[g];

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
        // nome da imagem com 2 dígitos (grupo_01.bmp, grupo_02.bmp...)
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

// junta saida/grupos.csv (arquivo;indice;grupo) com saida/especies_grupos.csv
// (grupo;especie;...) e grava rotulos_grupos.csv (arquivo;indice;especie;grupo)
// (modo --aplicar-grupos)
int aplicarEspeciesDosGrupos(const string& csv_grupos, const string& csv_especies, const string& saida) {
    ifstream arquivo_especies(csv_especies);
    if (!arquivo_especies) {
        cout << "Nao foi possivel abrir " << csv_especies << endl;
        return 1;
    }

    // espécie informada para cada grupo
    map<int, int> especie_por_grupo;
    for (const vector<string>& campos : lerCsv(arquivo_especies, true)) {
        if (!soDigitos(campos[0])) {
            continue;   // cabecalho ou linha estranha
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

    ofstream arquivo_saida(saida);
    arquivo_saida << "# gerado por --aplicar-grupos: arquivo;indice;especie;grupo\n";
    arquivo_saida << "arquivo;indice;especie;grupo\n";

    // cada folha recebe a espécie do seu grupo (grupos sem espécie são pulados)
    int escritas = 0;
    for (const vector<string>& campos : lerCsv(arquivo_grupos, false)) {
        const string& arquivo = campos[0];
        const string& indice = campos[1];
        const string& grupo_texto = campos[2];
        if (!soDigitos(indice) || !soDigitos(grupo_texto)) {
            continue;   // cabecalho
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
