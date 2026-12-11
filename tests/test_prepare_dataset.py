import random
import unittest

from scripts.prepare_dataset import (convert_bitext, convert_boolq, convert_goemotions,
                             convert_squad, convert_sst5, stratified_sample)


class PrepareDatasetTests(unittest.TestCase):
    def test_boolq_and_rubrics_keep_expected_types(self):
        yes, *_ = next(convert_boolq([{'passage': 'The light is on.', 'question': 'is the light on', 'answer': True}]))
        self.assertEqual(yes['instructions'], 'Is the light on?')
        self.assertIs(yes['expected'], True)
        emotions = [{'id': 'a', 'text': 'This is annoying.', 'labels': [3]},
                    {'id': 'b', 'text': 'This is mixed.', 'labels': [2, 27]}]
        scores = list(convert_goemotions(emotions))
        self.assertEqual(len(scores), 1)
        self.assertEqual(scores[0][0]['criteria'][scores[0][0]['expected']], 'Annoyance')
        review, *_ = next(convert_sst5([{'text': 'Wonderful story.', 'label': 4}]))
        self.assertEqual(review['criteria'][review['expected']], 'Very positive')

    def test_squad_grounding_and_abstention(self):
        context = 'The ferry leaves Rome on Sunday and arrives in Genoa.'
        rows = [dict(context=context, id=str(i), question=question, answers={'text': answers})
                for i, (question, answers) in enumerate([
                    ('When does the ferry leave?', ['Sunday']), ('Where does it arrive?', ['Genoa']),
                    ('Where does it leave from?', ['Rome']), ('How much does a ticket cost?', []),
                ])]
        converted = {source_id: row for row, _, source_id in convert_squad(rows, random.Random(42), 1000)}
        self.assertEqual(converted['0']['criteria'][converted['0']['expected']], 'Sunday')
        self.assertIsNone(converted['3']['expected'])
        self.assertTrue(all(value in context for value in converted['3']['criteria'].values()))

    def test_bitext_holds_out_entire_intents(self):
        rows = [{'instruction': f'Text {intent} {i}', 'category': 'REFUND', 'intent': intent}
                for intent in ('get_refund', 'track_refund', 'refund_policy') for i in range(3)]
        train = {intent for _, _, intent in convert_bitext(rows, 'train', 42)}
        validation = {intent for _, _, intent in convert_bitext(rows, 'validation', 42)}
        self.assertTrue(train and validation)
        self.assertTrue(train.isdisjoint(validation))

    def test_sampling_balances_labels_and_excludes_states(self):
        rows = [{'passage': f'Unique passage {i}', 'question': 'Is it unique?', 'answer': i < 10}
                for i in range(15)]
        blocked = {'unique passage 0'}
        sampled = stratified_sample(convert_boolq(rows), 'boolq', 8, blocked, 1000, random.Random(42))
        self.assertEqual(sum(row['expected'] for row, _, _ in sampled), 4)
        self.assertNotIn('Unique passage 0', {row['state'] for row, _, _ in sampled})
        self.assertEqual(len(blocked), 9)


if __name__ == '__main__':
    unittest.main()
