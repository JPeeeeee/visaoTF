"""
Script para download seletivo do dataset DVM-CAR (Figshare oficial: DOI 10.6084/m9.figshare.19586296).
Baixa exatamente os 4 modelos utilizados no artigo de referência:
- Honda Civic (5.353 imagens)
- Volkswagen Polo (5.997 imagens)
- Audi Q3 (8.241 imagens)
- Jeep Renegade (2.373 imagens)

Utiliza requisições HTTP Range no arquivo ZIP64 oficial do DVM-CAR para baixar apenas
os ~222 MB referentes às 21.964 imagens dos 4 modelos (evitando o download completo de 14,6 GB).
"""

import os
import struct
import urllib.request
import zlib
from pathlib import Path

FIGSHARE_URL = "https://ndownloader.figshare.com/files/34792453"
CD_OFFSET = 14382671809

# Intervalos aproximados (em MB) dentro do Central Directory onde cada marca/modelo está indexado
TARGETS = {
    "Honda/Civic": (30, 35),
    "Volkswagen/Polo": (112, 117),
    "Jeep/Renegade": (120, 124),
    "Audi/Q3": (193, 197),
}

OUTPUT_DIR = Path("dataset/DVM-CAR")


def fetch_range(url: str, start: int, end: int, retries: int = 3) -> bytes:
    """Baixa um intervalo específico de bytes via HTTP Range."""
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url,
                headers={
                    "Range": f"bytes={start}-{end}",
                    "User-Agent": "Mozilla/5.0 (UFPR-ComputerVision-Project)",
                },
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                return resp.read()
        except Exception as e:
            if attempt == retries - 1:
                raise
            print(f"  [Aviso] Tentativa {attempt + 1} falhou ({e}). Tentando novamente...")
    return b""


def parse_central_directory_for_target(target: str, mb_start: int, mb_end: int):
    """Lê a fatia do Central Directory do ZIP64 e retorna os metadados das imagens do modelo."""
    start = CD_OFFSET + mb_start * 1_000_000
    end = CD_OFFSET + mb_end * 1_000_000 - 1
    data = fetch_range(FIGSHARE_URL, start, end)

    pos = data.find(b"PK\x01\x02")
    entries = []
    prefix = f"resized_DVM/{target}/"

    while pos != -1 and pos + 46 <= len(data):
        if data[pos : pos + 4] != b"PK\x01\x02":
            pos = data.find(b"PK\x01\x02", pos + 1)
            continue

        comp_method = struct.unpack("<H", data[pos + 10 : pos + 12])[0]
        (
            comp_size,
            uncomp_size,
            fname_len,
            extra_len,
            comment_len,
            _,
            _,
            _,
            rel_offset,
        ) = struct.unpack("<IIHHHHHII", data[pos + 20 : pos + 46])

        fname = data[pos + 46 : pos + 46 + fname_len].decode("utf-8", errors="ignore")
        extra = data[pos + 46 + fname_len : pos + 46 + fname_len + extra_len]

        # Suporte a campos ZIP64 quando offset ou tamanho excede 4 GB (0xFFFFFFFF)
        if (
            rel_offset == 0xFFFFFFFF
            or comp_size == 0xFFFFFFFF
            or uncomp_size == 0xFFFFFFFF
        ):
            epos = 0
            while epos + 4 <= len(extra):
                header_id, data_size = struct.unpack("<HH", extra[epos : epos + 4])
                if header_id == 0x0001:
                    ep = epos + 4
                    if uncomp_size == 0xFFFFFFFF:
                        uncomp_size = struct.unpack("<Q", extra[ep : ep + 8])[0]
                        ep += 8
                    if comp_size == 0xFFFFFFFF:
                        comp_size = struct.unpack("<Q", extra[ep : ep + 8])[0]
                        ep += 8
                    if rel_offset == 0xFFFFFFFF:
                        rel_offset = struct.unpack("<Q", extra[ep : ep + 8])[0]
                        ep += 8
                    break
                epos += 4 + data_size

        if fname.startswith(prefix) and fname.lower().endswith(".jpg"):
            entries.append((fname, rel_offset, comp_size, uncomp_size, comp_method))

        pos += 46 + fname_len + extra_len + comment_len

    entries.sort(key=lambda x: x[1])
    return entries


def extract_model_images(target: str, entries: list):
    """Baixa o bloco contíguo de bytes do modelo e extrai cada imagem mantendo a estrutura original."""
    if not entries:
        print(f"Nenhuma entrada encontrada para {target}.")
        return 0

    # Verifica se já foram extraídas
    first_rel = entries[0][0].replace("resized_DVM/", "", 1)
    last_rel = entries[-1][0].replace("resized_DVM/", "", 1)
    if (OUTPUT_DIR / first_rel).exists() and (OUTPUT_DIR / last_rel).exists():
        existing = sum(
            1 for e in entries if (OUTPUT_DIR / e[0].replace("resized_DVM/", "", 1)).exists()
        )
        if existing == len(entries):
            print(f"  -> {target}: todas as {len(entries)} imagens já estão baixadas.")
            return len(entries)

    min_offset = entries[0][1]
    last_fname, last_offset, last_comp_size, _, _ = entries[-1]
    max_offset = last_offset + 30 + len(last_fname.encode("utf-8")) + last_comp_size + 512

    total_span = max_offset - min_offset
    print(
        f"  -> Baixando bloco de {target} ({len(entries)} imagens, {total_span / 1e6:.2f} MB)..."
    )

    # Baixa em chunks de 15 MB para mostrar progresso e evitar timeouts
    chunk_size = 15 * 1_000_000
    buffer = bytearray()
    cur = min_offset
    while cur <= max_offset:
        chunk_end = min(cur + chunk_size - 1, max_offset)
        part = fetch_range(FIGSHARE_URL, cur, chunk_end)
        buffer.extend(part)
        cur = chunk_end + 1
        pct = min(100.0, len(buffer) * 100.0 / (total_span + 1))
        print(f"     Progresso {target}: {len(buffer)/1e6:.1f}/{total_span/1e6:.1f} MB ({pct:.0f}%)")

    extracted = 0
    for fname, rel_offset, comp_size, uncomp_size, comp_method in entries:
        local_pos = rel_offset - min_offset
        if buffer[local_pos : local_pos + 4] != b"PK\x03\x04":
            continue

        lf_fname_len, lf_extra_len = struct.unpack(
            "<HH", buffer[local_pos + 26 : local_pos + 30]
        )
        data_start = local_pos + 30 + lf_fname_len + lf_extra_len
        raw_data = bytes(buffer[data_start : data_start + comp_size])

        if comp_method == 0:
            img_bytes = raw_data
        elif comp_method == 8:
            img_bytes = zlib.decompress(raw_data, -zlib.MAX_WBITS)
        else:
            continue

        rel_path = fname.replace("resized_DVM/", "", 1)
        out_path = OUTPUT_DIR / rel_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "wb") as f:
            f.write(img_bytes)
        extracted += 1

    print(f"  -> {target}: {extracted} imagens salvas em {OUTPUT_DIR / target}")
    return extracted


def main():
    print("=" * 70)
    print("DOWNLOAD DO DATASET DVM-CAR (Honda Civic, VW Polo, Audi Q3, Jeep Renegade)")
    print("=" * 70)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    total_extracted = 0
    for target, (mb_start, mb_end) in TARGETS.items():
        print(f"\n[1/2] Localizando índice para {target} no DVM-CAR...")
        entries = parse_central_directory_for_target(target, mb_start, mb_end)
        print(f"[2/2] Extraindo {len(entries)} imagens de {target}...")
        total_extracted += extract_model_images(target, entries)

    print("\n" + "=" * 70)
    print(f"Download concluído com sucesso! Total de imagens: {total_extracted}")
    print(f"Diretório dos dados: {OUTPUT_DIR.resolve()}")
    print("=" * 70)


if __name__ == "__main__":
    main()
