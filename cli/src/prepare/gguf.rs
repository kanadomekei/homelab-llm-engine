//! Whether a model's file can be prepared, from what stands at its beginning: that takes no time, where finding out later takes minutes.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufReader, Read, Seek};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, SystemTime};

use serde_json::Value;

use super::prepared::number_of;
use crate::Problem;

/// What we want to know of a file, or of all parts of one.
#[derive(Default)]
struct Header {
    kind: String,                   // general.architecture
    numbers: BTreeMap<String, u64>, // the whole ones, such as gemma4.block_count
    tensors: Vec<(String, u32)>,    // with GGUF's number of the form of its weights
}

type Look = (u64, SystemTime); // a file's size, and when it was written

/// Why this file cannot be prepared, if so.
pub fn problem(file: &Path) -> Option<String> {
    match read_all(file) {
        Ok(header) => refusal(&header),
        Err(problem) => Some(problem.to_string()),
    }
}

fn refusal(header: &Header) -> Option<String> {
    let [families, forms] = [include_str!("../../../format/families.json"), include_str!("../../../format/weights.json")]
        .map(|text| serde_json::from_str::<Value>(text).expect("format/ is JSON"));
    let Some(family) = families.get(&header.kind) else {
        return Some(format!("there is no definition for models of the kind {:?}", header.kind));
    };
    if let Some(why) = family["refused"].as_array().into_iter().flatten().find_map(|rule| refused_by(rule, header, &forms)) {
        return Some(why);
    }
    let forms: BTreeMap<u64, (&String, &Value)> =
        forms.as_object()?.iter().filter_map(|(name, form)| Some((form["gguf"].as_u64()?, (name, form)))).collect();
    let mut experts: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new(); // by layer, the forms in which the kernels would get them
    for (name, number) in &header.tensors {
        let Some((form_name, form)) = forms.get(&u64::from(*number)) else {
            return Some(format!("its weights are partly in a form that is not known here (GGUF type {number}: {name})"));
        };
        if let Some(layer) = name.strip_suffix("_exps.weight").and_then(|rest| rest.split('.').nth(1)) {
            let form = form["experts"].as_str().unwrap_or(form_name);
            if !family["experts"].as_array()?.iter().any(|usable| usable == form) {
                return Some(format!("models of this kind cannot have their experts in {form_name} ({name})"));
            }
            experts.entry(layer).or_default().insert(form);
        }
    }
    if let Some((layer, _)) = experts.iter().find(|(_, forms)| forms.len() > 1) {
        return Some(format!("the matrices of the experts of layer {layer} are in different forms"));
    }
    if experts.is_empty() && family["without_experts"] != true {
        return Some("it has no experts".into());
    }
    None
}

/// What the family's definition in models/ cannot do, as format/families.json says it. A rule has "numbers", which must be 0 or missing, or
/// "matrices", which must be in this "form"; with "if", only when this tensor is in it.
fn refused_by(rule: &Value, header: &Header, forms: &Value) -> Option<String> {
    let has = |key: &str, name: &str| rule[key].as_array().is_some_and(|all| all.iter().any(|one| one == name));
    let why = rule["why"].as_str()?;
    let in_family = |name: &str| name.split_once('.').map_or("", |(_, rest)| rest).to_string();
    if header.numbers.iter().any(|(name, n)| *n != 0 && has("numbers", &in_family(name))) {
        return Some(why.into());
    }
    let right = forms[rule["form"].as_str()?]["gguf"].as_u64()?;
    let is_right = |form: u32| u64::from(form) == right;
    if !rule["if"].is_null() && !header.tensors.iter().any(|(name, form)| rule["if"] == *name && is_right(*form)) {
        return None;
    }
    let in_layer = |name: &str| name.strip_prefix("blk.").and_then(|rest| rest.split_once('.')).map_or(name.to_string(), |(_, rest)| rest.into());
    let wrong = header.tensors.iter().find(|(name, form)| has("matrices", &in_layer(name)) && !is_right(*form));
    wrong.map(|(name, _)| format!("{why} ({name} is not)"))
}

fn read_all(file: &Path) -> Result<Header, Problem> {
    let mut all = Header::default();
    for part in parts_of(file) {
        read(&mut BufReader::new(File::open(&part).map_err(|e| format!("{}: {e}", part.display()))?), &mut all)?;
    }
    Ok(all)
}

/// Another one if the file was replaced by one that says something else of itself, even if it has the same name and size. Weights alone that
/// are others do not show: to read them all takes too long. As in models/__main__.py.
///
/// It is asked for at every question, so it is read only once while the files keep their sizes and times. But not if they were written just
/// now: the clock for files is coarse, and they could change once more at the same time.
pub fn number(file: &Path) -> Result<String, Problem> {
    static KNOWN: Mutex<BTreeMap<PathBuf, (Vec<Look>, String)>> = Mutex::new(BTreeMap::new());
    let parts = parts_of(file);
    let now = parts.iter().map(|part| part.metadata().and_then(|m| Ok((m.len(), m.modified()?)))).collect::<Result<Vec<_>, _>>()?;
    if let Some((_, number)) = KNOWN.lock().unwrap().get(file).filter(|(then, _)| *then == now) {
        return Ok(number.clone());
    }
    let number = number_in(parts)?;
    if now.iter().all(|(_, time)| time.elapsed().is_ok_and(|ago| ago > Duration::from_secs(1))) {
        KNOWN.lock().unwrap().insert(file.into(), (now, number.clone()));
    }
    Ok(number)
}

fn number_in(parts: Vec<PathBuf>) -> Result<String, Problem> {
    let mut all = String::new();
    for part in parts {
        let mut from = BufReader::new(File::open(part)?);
        read(&mut from, &mut Header::default())?;
        let end = from.stream_position()?;
        from.rewind()?;
        let mut header = vec![];
        from.take(end).read_to_end(&mut header)?;
        all += &number_of(&header);
    }
    Ok(number_of(all.as_bytes()))
}

/// All files of a model, of which this is the first: large ones come as NAME-00001-of-00003.gguf and so on.
fn parts_of(file: &Path) -> Vec<PathBuf> {
    let name = file.file_name().and_then(|n| n.to_str()).unwrap_or_default();
    let split = name.strip_suffix(".gguf").and_then(|stem| stem.rsplit_once("-00001-of-"));
    let Some((begin, count)) = split.and_then(|(begin, count)| Some((begin, count.parse::<usize>().ok()?))) else {
        return vec![file.into()];
    };
    (1..=count).map(|i| file.with_file_name(format!("{begin}-{i:05}-of-{count:05}.gguf"))).collect()
}

fn read(from: &mut (impl Read + Seek), to: &mut Header) -> Result<(), Problem> {
    if bytes::<4>(from).ok() != Some(*b"GGUF") || u32::from_le_bytes(bytes(from)?) != 3 {
        return Err("it is not a GGUF version 3 file".into());
    }
    let (tensors, pairs) = (long(from)?, long(from)?);
    for _ in 0..pairs {
        let name = text(from)?;
        let kind = u32::from_le_bytes(bytes(from)?);
        match kind {
            8 if name == "general.architecture" => to.kind = text(from)?,
            4 | 10 => {
                let number = if kind == 4 { u32::from_le_bytes(bytes(from)?).into() } else { long(from)? };
                to.numbers.insert(name, number);
            }
            _ => skip(from, kind)?,
        }
    }
    for _ in 0..tensors {
        let name = text(from)?;
        let dimensions = u32::from_le_bytes(bytes(from)?);
        from.seek_relative(8 * i64::from(dimensions))?;
        to.tensors.push((name, u32::from_le_bytes(bytes(from)?)));
        from.seek_relative(8)?;
    }
    Ok(())
}

fn bytes<const N: usize>(from: &mut impl Read) -> Result<[u8; N], Problem> {
    let mut out = [0; N];
    from.read_exact(&mut out)?;
    Ok(out)
}

fn long(from: &mut impl Read) -> Result<u64, Problem> {
    Ok(u64::from_le_bytes(bytes(from)?))
}

fn text(from: &mut impl Read) -> Result<String, Problem> {
    let size = long(from)?;
    let mut out = vec![];
    if from.take(size).read_to_end(&mut out)? as u64 != size {
        return Err("the file ends too early".into());
    }
    Ok(String::from_utf8_lossy(&out).into_owned())
}

/// Goes past a value of one of GGUF's kinds.
fn skip(from: &mut (impl Read + Seek), kind: u32) -> Result<(), Problem> {
    let (kind, count) = if kind == 9 { (u32::from_le_bytes(bytes(from)?), long(from)?) } else { (kind, 1) };
    let size = match kind {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4..=6 => 4,
        10..=12 => 8,
        8 => {
            for _ in 0..count {
                let size = long(from)?;
                from.seek_relative(size.try_into()?)?;
            }
            return Ok(());
        }
        9 => {
            for _ in 0..count {
                skip(from, 9)?;
            }
            return Ok(());
        }
        _ => return Err(format!("it has a value of the unknown kind {kind}").into()),
    };
    from.seek_relative(count.checked_mul(size).ok_or("the file is broken")?.try_into()?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn said(text: &str) -> Vec<u8> {
        [&(text.len() as u64).to_le_bytes(), text.as_bytes()].concat()
    }

    #[test]
    fn a_header_is_read() {
        let mut file = [b"GGUF".as_slice(), &3u32.to_le_bytes(), &1u64.to_le_bytes(), &3u64.to_le_bytes()].concat();
        // an array of two texts, a number, and the kind of model
        file.extend([said("words"), 9u32.to_le_bytes().into(), 8u32.to_le_bytes().into(), 2u64.to_le_bytes().into(), said("a"), said("bc")].concat());
        file.extend([said("count"), 4u32.to_le_bytes().into(), 7u32.to_le_bytes().into()].concat());
        file.extend([said("general.architecture"), 8u32.to_le_bytes().into(), said("gemma4")].concat());
        file.extend([said("blk.0.x"), 2u32.to_le_bytes().into(), vec![0; 16], 40u32.to_le_bytes().into(), vec![0; 8]].concat());
        let mut header = Header::default();
        read(&mut Cursor::new(&file), &mut header).unwrap();
        assert_eq!((header.kind.as_str(), &header.tensors[..]), ("gemma4", &[("blk.0.x".to_string(), 40)][..]));
        assert_eq!(header.numbers, [("count".to_string(), 7)].into());
        assert!(read(&mut Cursor::new(&file[..60]), &mut header).is_err());
        assert!(read(&mut Cursor::new(b"nothing"), &mut header).is_err());
    }

    fn header_of(kind: &str, number: (&str, u64), tensors: &[(&str, u32)]) -> Header {
        let tensors = tensors.iter().map(|(name, form)| (name.to_string(), *form)).collect();
        Header { kind: kind.into(), numbers: [(number.0.to_string(), number.1)].into(), tensors }
    }

    #[test]
    fn what_a_definition_cannot_do_is_refused() {
        let why = |kind: &str, number: (&str, u64), tensors: &[(&str, u32)]| refusal(&header_of(kind, number, tensors)).unwrap_or_default();
        let [per_layer, shared] = ["gemma4.embedding_length_per_layer_input", "gemma4.attention.shared_kv_layers"];
        assert!(why("gemma4", (per_layer, 256), &[]).contains("E4B") && why("gemma4", (shared, 18), &[]).contains("E4B"));
        assert_eq!(why("gemma4", (per_layer, 0), &[("token_embd.weight", 2), ("blk.0.attn_norm.weight", 0), ("blk.0.ffn_down_exps.weight", 8)]), "");
        for wrong in ["token_embd.weight", "blk.0.attn_q.weight", "blk.11.ffn_down.weight"] {
            assert!(why("gemma4", (shared, 0), &[("blk.0.attn_k.weight", 2), (wrong, 8)]).ends_with(&format!("({wrong} is not)")), "{wrong}");
        }
        for (forms, good) in [([2, 2, 12], true), ([8, 2, 2], true), ([12, 8, 2], true), ([2, 8, 2], false)] {
            let names = ["blk.0.ffn_gate.weight", "blk.3.shortconv.in_proj.weight", "blk.3.ffn_up_exps.weight"];
            let mut tensors: Vec<_> = names.into_iter().zip(forms).collect();
            tensors.push(("token_embd.weight", 8));
            assert_eq!(why("lfm2moe", ("", 0), &tensors).is_empty(), good, "{forms:?}");
        }
    }

    #[test]
    fn what_cannot_be_prepared_is_refused() {
        let why = |kind: &str, tensors: &[(&str, u32)]| refusal(&header_of(kind, ("", 0), tensors)).unwrap_or_default();
        let [gate, down, next] = ["blk.0.ffn_gate_exps.weight", "blk.0.ffn_down_exps.weight", "blk.1.ffn_down_exps.weight"];
        assert_eq!(why("qwen35moe", &[(gate, 12), (down, 12), (next, 13), ("output.weight", 14)]), ""); // Q4_K, then Q5_K
        assert!(why("llama", &[(gate, 12)]).contains("llama"));
        assert!(why("qwen35moe", &[(gate, 23)]).contains("type 23"));
        assert!(why("qwen35moe", &[(gate, 12), (down, 8)]).contains("different forms"));
        assert!(why("gpt-oss", &[(gate, 2)]).contains("cannot have"));
        assert!(why("gpt-oss", &[("output.weight", 8)]).contains("no experts"));
    }

    #[test]
    fn all_parts_of_a_file_are_known() {
        assert_eq!(parts_of(Path::new("d/a-00001-of-00002.gguf")), ["d/a-00001-of-00002.gguf", "d/a-00002-of-00002.gguf"].map(PathBuf::from));
        assert_eq!(parts_of(Path::new("d/a.gguf")), [PathBuf::from("d/a.gguf")]);
    }
}
