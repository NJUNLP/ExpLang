import re
import math
import json
from pathlib import Path
from math_verify import parse, verify
from math_verify.metric import math_metric
from math_verify.parser import ExprExtractionConfig, LatexExtractionConfig
import argparse
import jsonlines
from lingua import Language, LanguageDetectorBuilder
from transformers import AutoTokenizer


prefixes_to_langs = {
    "Okay": "en",
    "好的": "zh",
    "De acuerdo": "es",
    "D'accord": "fr",
    "In Ordnung": "de",
    "わかりました": "ja",
    "Хорошо": "ru",
    "Va bene": "it",
    "Tudo bem": "pt",
    "알겠습니다": "ko",
    "حسنًا": "ar",
    "ตกลง": "th",
    "Được rồi": "vi",
    "Oke": "id",
    "בסדר": "he",
    "În regulă": "ro",
    "Sawa": "sw"
}

# prefixes_to_langs = {
#     "Let's think about this problem in English.": "en",
#     "Let's think about this problem in Chinese.": "zh",
#     "Let's think about this problem in Spanish.": "es",
#     "Let's think about this problem in French.": "fr",
#     "Let's think about this problem in German.": "de",
#     "Let's think about this problem in Japanese.": "ja",
#     "Let's think about this problem in Russian.": "ru",
#     "Let's think about this problem in Italian.": "it",
#     "Let's think about this problem in Portuguese.": "pt",
#     "Let's think about this problem in Korean.": "ko",
#     "Let's think about this problem in Arabic.": "ar",
#     "Let's think about this problem in Thai.": "th",
#     "Let's think about this problem in Vietnamese.": "vi"
# }

# prefixes_to_langs = {
#     "Let's think about this problem in English.": "en",
#     "让我们用中文思考这个问题。": "zh",
#     "Pensemos en este problema en español.": "es",
#     "Réfléchissons à ce problème en français.": "fr",
#     "Lasst uns dieses Problem auf Deutsch betrachten.": "de",
#     "この問題を日本語で考えてみましょう。": "ja",
#     "Давайте рассмотрим эту проблему на русском языке.": "ru",
#     "Riflettiamo su questo problema in italiano.": "it",
#     "Vamos pensar sobre este problema em português.": "pt",
#     "이 문제를 한국어로 생각해 봅시다.": "ko",
#     "دعونا نفكر في هذه المشكلة باللغة العربية.": "ar",
#     "ลองมาพิจารณาปัญหานี้ในมุมมองของภาษาไทยกัน": "th",
#     "Chúng ta hãy cùng suy nghĩ về vấn đề này bằng tiếng Việt.": "vi",
#     "Mari kita pikirkan masalah ini dalam bahasa Indonesia.": "id",
#     "בואו נחשוב על הבעיה הזו בעברית.": "he",
#     "Să ne gândim la această problemă în limba românească.": "ro",
#     "Hebu tufikirie tatizo hili kwa Kiswahili.": "sw"   
# }

selection_pattern = re.compile(r"<lang_select>\n(.*?)\n</lang_select>")
thinking_pattern = re.compile(r"<think>([\s\S]*?)</think>")
detector = LanguageDetectorBuilder.from_all_languages().build()

verify_func = math_metric(
    gold_extraction_target=(LatexExtractionConfig(),),
    pred_extraction_target=(ExprExtractionConfig(), LatexExtractionConfig()),
)


def detect_assistant_prefix(tokenizer_instance):
    try:
        rendered_prompt = tokenizer_instance.apply_chat_template(
            [{"role": "user", "content": ""}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
    except (ValueError, TypeError):
        return None

    rendered_prompt = rendered_prompt.rstrip()
    for prefix in ("<lang_select>", "<think>"):
        if rendered_prompt.endswith(prefix):
            return prefix
    return None


def restore_assistant_prefix(output, assistant_prefix):
    if assistant_prefix is None or assistant_prefix in output:
        return output

    separator = "" if output.startswith(("\n", "\r")) else "\n"
    return assistant_prefix + separator + output


def summarize_dataset_runs(sample_values, metric_name, empty_run_value=None):
    run_counts = {len(values) for values in sample_values}
    if len(run_counts) != 1:
        raise ValueError(
            f"{metric_name} requires the same number of runs for every sample; "
            f"observed run counts: {sorted(run_counts)}"
        )
    if not run_counts:
        raise ValueError(f"{metric_name} has no samples")

    num_runs = next(iter(run_counts))
    if num_runs == 0:
        raise ValueError(f"{metric_name} samples contain no runs")

    run_means = []
    for run_idx in range(num_runs):
        run_values = [
            values[run_idx]
            for values in sample_values
            if values[run_idx] is not None
        ]
        if not run_values:
            if empty_run_value is None:
                raise ValueError(f"{metric_name} run {run_idx} has no samples")
            run_means.append(empty_run_value)
        else:
            run_means.append(sum(run_values) / len(run_values))

    overall_mean = sum(run_means) / num_runs
    return overall_mean, standard_error(run_means), num_runs


def standard_error(values):
    if len(values) < 2:
        return 0.0
    mean_value = sum(values) / len(values)
    return math.sqrt(
        sum((value - mean_value) ** 2 for value in values)
        / (len(values) - 1)
    ) / math.sqrt(len(values))


def load_selected_ids(path):
    selected_ids = set()
    with Path(path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            value = line.strip()
            if not value:
                continue
            try:
                sample_id = json.loads(value)
            except json.JSONDecodeError:
                sample_id = value
            if isinstance(sample_id, (dict, list)):
                raise ValueError(
                    f"Selected ID on line {line_number} must be a scalar"
                )
            selected_ids.add(sample_id)
    return selected_ids


def write_compliant_ids(path, sample_ids):
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as stream:
        for sample_id in sample_ids:
            stream.write(json.dumps(sample_id, ensure_ascii=False) + "\n")


# def extract(output, use_cot=True):
#     if use_cot:
#         if 'Final Answer' in output:
#             output_tail = output.split('Final Answer')[-1]
#         elif '\n\n' in output:
#             output_tail = output.split('\n\n')[-1]
#         else:
#             output_tail = output[-32:]
#     else:
#         output_tail = output
    
#     # extract the final answer using regex, pattern: "$$\n\\boxed{<answer>}\n$$"
#     pattern = re.compile(r"\$\$\s*\\boxed\{([\s\S]*?)\}\s*\$\$")
#     match = pattern.search(output_tail)
#     if match:
#         answer = match.group(1).strip()
#         answer = answer.replace('\\dfrac', '\\frac')
#         return answer
#     else:
        # return None
    
def evaluate_response(ground_truth_answer, output_response):
    extracted_answer = output_response
    if extracted_answer is None:
        return False
    gold = "\\boxed{" + ground_truth_answer + "}"
    score = 0.0
    try:
        score, _ = verify_func([gold], [extracted_answer])  # 0.0 or 1.0
    except:
        pass
    is_correct = score > 0.5
    return is_correct

def evaluate_one_sample(
    tokenizer_instance,
    sample,
    language,
    control_method,
    filter_outputs=False,
    strict_compliant=False,
    assistant_prefix=None,
):
    ground_truth_answer = sample['reference']
    outputs = sample['responses']  # list of model outputs
    correctness_results = dict()
    correctness_sequence = []
    language_results = []  # whether it follows language selection
    length_results = []
    if filter_outputs:
        filtered_outputs = []  # store compliant and correct outputs
    # assert len(outputs) == len(prefixes_to_langs) - 1  # excluding 'en'

    for output in outputs:
        output = restore_assistant_prefix(output, assistant_prefix)

        # check language compliance
        if language == 'en':
            expected_lang = 'en'
        else:
            if control_method == 'prefix':
                for prefix, lang in prefixes_to_langs.items():
                    if output.startswith(f"<think>\n{prefix}"):
                        expected_lang = lang
                        break
                else:
                    if language == "self":
                        expected_lang = "unknown"
                    else:
                        raise ValueError("Output does not start with any known language prefix.")
            elif control_method == 'lang_select':
                # extract the language tag with regex
                match = selection_pattern.search(output)
                lang_tag = match.group(1) if match else None
                if lang_tag:
                    expected_lang = lang_tag
                else:
                    raise ValueError("Language tag not found in output.")
            elif control_method == 'none':
                expected_lang = "en"
            else:
                raise ValueError("Unknown control method.")
        
        thinking_part_match = thinking_pattern.search(output)
        if not thinking_part_match:
            # check if thinking part exists but </think> is missing
            if "<think>" in output:
                thinking_text = output.split("<think>")[-1]
            else:
                # raise ValueError(f"Thinking part not found in output: {output}")
                thinking_text = ""
        else:
            # thinking_text = thinking_part_match.group(0).strip("<think>").strip("</think>").strip()
            thinking_text = thinking_part_match.group(1).strip()
        thinking_language = detector.detect_language_of(thinking_text) if thinking_text else None
        if thinking_language:
            thinking_language = thinking_language.iso_code_639_1.name.lower()
        is_compliant = expected_lang == thinking_language
        language_results.append(is_compliant)

        is_correct = evaluate_response(ground_truth_answer, output)
        if strict_compliant and not is_compliant:
            is_correct = False  # if not compliant, mark as incorrect
        correctness_sequence.append(is_correct)
        if expected_lang not in correctness_results:
            correctness_results[expected_lang] = []
        correctness_results[expected_lang].append(is_correct)
        
        thinking_len = len(tokenizer_instance(thinking_text, add_special_tokens=False)["input_ids"])
        # if thinking_len > 4096:
        #     breakpoint()
        # thinking_len = len(thinking_text.strip())  # count character numbers
        length_results.append(thinking_len)

        if filter_outputs:
            if is_compliant and is_correct:
                filtered_outputs.append({"language": expected_lang, "output": output})
    
    if not filter_outputs:
        return correctness_results, correctness_sequence, language_results, length_results
    else:
        return correctness_results, correctness_sequence, language_results, length_results, filtered_outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate model responses against ground truth answers and give accuracy and pass@k.")
    parser.add_argument('--input_file', type=str, required=True, help='Path to the input jsonl file containing samples.')
    parser.add_argument('--language', type=str, default='en', help='en or multilingual or self')
    parser.add_argument('--control_method', type=str, default='prefiex', help='prefix or lang_select or none')
    parser.add_argument('--model_path', type=str, default='model/Qwen3-4B', help='path of the model (to get tokenizer)')
    parser.add_argument('--filter_outputs', action='store_true', help='Whether to filter outputs to only compliant and correct ones.')
    parser.add_argument('--compliant_only', action='store_true', help='Whether to evaluate only on compliant outputs.')
    parser.add_argument('--strict_compliant', action='store_true', help='If set, mark non-compliant outputs as incorrect.')
    parser.add_argument('--lang_rate', action='store_true', help='Whether to evaluate language rate.')
    parser.add_argument(
        '--compliant_ids_output',
        type=str,
        default=None,
        help=(
            "JSONL path for IDs with at least one compliant response. "
            "Used with --compliant_only; defaults beside the input file."
        ),
    )
    parser.add_argument(
        '--selected_ids_file',
        type=str,
        default=None,
        help="Evaluate only records whose IDs occur in this JSONL ID file.",
    )
    args = parser.parse_args()

    # Load input samples
    samples = []
    with jsonlines.open(args.input_file, 'r') as reader:
        for obj in reader:
            samples.append(obj)
    print(f"Loaded {len(samples)} samples from {args.input_file}")

    if args.selected_ids_file:
        selected_ids = load_selected_ids(args.selected_ids_file)
        samples = [sample for sample in samples if sample.get("id") in selected_ids]
        print(
            f"Selected {len(samples)} samples using IDs from "
            f"{args.selected_ids_file}"
        )
        if not samples:
            raise ValueError("No input records matched the selected IDs")

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    assistant_prefix = detect_assistant_prefix(tokenizer)
    if assistant_prefix:
        print(f"Detected chat-template assistant prefix: {assistant_prefix}; restoring it only when missing")
    
    # Evaluate each sample
    all_passk = [] # k = all
    sample_correctness_by_run = []
    sample_compliance_by_run = []
    sample_lengths_by_run = []
    per_language_acc = dict()
    compliant_sample_ids = []
    
    for sample in samples:
        if args.filter_outputs:
            correctness_results, correctness_sequence, language_results, length_results, filtered_outputs = evaluate_one_sample(
                tokenizer,
                sample, 
                language=args.language, 
                control_method=args.control_method, 
                filter_outputs=True,
                assistant_prefix=assistant_prefix,
            )
            # breakpoint()
            with open(f"filtered_outputs.txt", 'a', encoding='utf-8') as f:
                if filtered_outputs:
                    for entry in filtered_outputs:
                        f.write(f"{entry}\n")
                    f.write("\n\n")
                else:
                    f.write("No compliant and correct outputs.\n\n")
                    
        else:
            correctness_results, correctness_sequence, language_results, length_results = evaluate_one_sample(
                tokenizer,
                sample, 
                language=args.language, 
                control_method=args.control_method,
                strict_compliant=args.strict_compliant,
                assistant_prefix=assistant_prefix,
            )

        for lang, results in correctness_results.items():
            if lang not in per_language_acc:
                per_language_acc[lang] = []
            per_language_acc[lang].extend(results)  # accumulate language-wise results across samples

        if args.compliant_only:
            if any(language_results):
                if "id" not in sample:
                    raise ValueError(
                        "Input record has no 'id' field for compliant-ID output"
                    )
                compliant_sample_ids.append(sample["id"])

            run_correctness = [
                is_correct if is_compliant else None
                for is_correct, is_compliant in zip(correctness_sequence, language_results)
            ]
            passk_values = [
                is_correct
                for is_correct, is_compliant in zip(correctness_sequence, language_results)
                if is_compliant
            ]
        else:
            run_correctness = correctness_sequence
            passk_values = correctness_sequence

        sample_correctness_by_run.append(run_correctness)
        sample_compliance_by_run.append(language_results)
        sample_lengths_by_run.append(length_results)

        passk = 1.0 if any(passk_values) else 0.0  # pass@k for this sample, k = all
        all_passk.append(passk)

    if args.compliant_only:
        compliant_ids_output = args.compliant_ids_output
        if compliant_ids_output is None:
            input_path = Path(args.input_file)
            compliant_ids_output = input_path.with_name(
                f"{input_path.stem}_compliant_ids.jsonl"
            )
        write_compliant_ids(compliant_ids_output, compliant_sample_ids)
        print(
            f"Saved {len(compliant_sample_ids)} compliant sample IDs to "
            f"{compliant_ids_output}"
        )

    # report to command line
    overall_compliance, se_compliance, compliance_runs = summarize_dataset_runs(
        sample_compliance_by_run, "compliance"
    )
    overall_length, se_length, length_runs = summarize_dataset_runs(
        sample_lengths_by_run, "thinking length"
    )
    num_runs = compliance_runs
    if length_runs != num_runs:
        raise ValueError(
            "Compliance and thinking-length metrics have inconsistent run counts"
        )

    if args.compliant_only and not compliant_sample_ids:
        overall_acc = 0.0
        se_acc = 0.0
        accuracy_runs = num_runs
    else:
        overall_acc, se_acc, accuracy_runs = summarize_dataset_runs(
            sample_correctness_by_run,
            "accuracy",
            empty_run_value=0.0 if args.compliant_only else None,
        )
    if accuracy_runs != num_runs:
        raise ValueError(
            "Accuracy, compliance, and thinking-length metrics have inconsistent run counts"
        )

    overall_passk = sum(all_passk) / len(all_passk)
    se_passk = standard_error(all_passk)

    print(f"Overall Accuracy: {100 * overall_acc:.1f} ± {100 * se_acc:.1f}")
    print(f"Overall Pass@k: {100 * overall_passk:.1f} ± {100 * se_passk:.1f}")
    print(f"Overall Thinking Length: {overall_length:.1f} ± {se_length:.1f}")
    print(f"Overall Language Compliance: {100 * overall_compliance:.1f} ± {100 * se_compliance:.1f}")

    if args.lang_rate:
        for lang in prefixes_to_langs.values():
            if lang in per_language_acc:
                results = per_language_acc[lang]
                lang_acc = sum(results) / len(results)
                lang_chosen_rate = len(results) / (len(samples) * num_runs)
            else:
                lang_acc = 0.0
                lang_chosen_rate = 0.0
            print(f"Lang {lang} Acc: {100 * lang_acc:.1f};\tRate: {lang_chosen_rate * 100:.1f}%")

