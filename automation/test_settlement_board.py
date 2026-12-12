"""Offline receipt geometry, uncertainty and icon checks. No OCR model needed."""
import json
from unittest import TestCase, skipUnless
from zipfile import ZipFile, is_zipfile

import cv2
import numpy as np

from auction.metadata import REF
from .settlement_board import BOARD_BOX, CATALOG, X, Y, _identity, read_settlement_board

REPLAY = REF / 'ZenlessZoneZero-Auction/data/replays/0e17926ecbd5d9590b272e9d.zip'


def example():
    """90 occupied cells, including a horizontal pair beside same-colour singles."""
    left,top,right,bottom = BOARD_BOX
    crop = np.full((bottom-top,right-left,3),21,np.uint8)
    for slot in range(90):
        y,x = divmod(slot,12)
        if slot==1:
            continue
        w = 2 if slot==0 else 1
        crop[Y[y]+1:Y[y+1]-1,X[x]+1:X[x+w]-1] = (30,165,215)
    return crop


class SettlementBoardTests(TestCase):
    def test_crop_parity_and_partial_bottom_rows(self):
        crop = example()
        frame = np.zeros((800,1280,3),np.uint8)
        left,top,right,bottom = BOARD_BOX
        frame[top:bottom,left:right] = crop
        result = read_settlement_board(crop)
        self.assertEqual(result,read_settlement_board(frame))
        self.assertEqual(result['status'],'complete')
        self.assertEqual(result['occupied_cells'],90)
        self.assertEqual(len(result['items']),89)
        self.assertEqual(result['items'][0],dict(x=1,y=1,w=2,h=1,q='S'))
        self.assertEqual(result['grid'][0][:4],[1,1,2,3])
        self.assertEqual(result['grid'][7][6:],[0]*6)
        self.assertEqual(result['grid'][8:],[[0]*12]*2)
        self.assertEqual(json.loads(json.dumps(result)),result)

    def test_unknown_gap_blank_and_bright_flash(self):
        crop = example()
        crop[Y[1]:Y[2],X[3]:X[4]] = 21
        result = read_settlement_board(crop)
        self.assertEqual(result['status'],'partial')
        self.assertEqual(result['grid'][1][3],0)
        # A few bright pixels on a dark slot do not establish its contents.
        crop[Y[1]+8,X[3]+8] = 100
        result = read_settlement_board(crop)
        self.assertEqual(result['status'],'partial')
        self.assertEqual(result['grid'][1][3],-1)
        for level in (0,255):
            result = read_settlement_board(np.full_like(crop,level))
            self.assertEqual(result['status'],'unavailable')
            self.assertFalse(result['items'])
            self.assertEqual(result['grid'],[[-1]*12]*10)
        with self.assertRaises(ValueError):
            read_settlement_board(crop[:-1])

    def test_price_popup_never_produces_complete_label(self):
        crop = example()
        crop[60:84,50:120] = (0,210,255)
        result = read_settlement_board(crop)
        self.assertEqual(result['status'],'partial')
        self.assertTrue(any('价签' in issue for issue in result['issues']))

    def test_missing_or_tied_art_abstains(self):
        icon = np.random.default_rng(17).integers(0,255,(16,16,4),dtype=np.uint8)
        icon[:,:,3] = 255
        card = icon[:,:,:3].copy()
        pool = [dict(id=1),dict(id=2)]
        self.assertIsNone(_identity(card,pool,{1:icon}))
        self.assertIsNone(_identity(card,pool,{1:icon,2:icon}))
        self.assertEqual(_identity(card,pool,{1:icon,2:icon[::-1]}),pool[0])

    @skipUnless(is_zipfile(REPLAY),'可选的公开回放未下载')
    def test_reference_replay_and_contradictory_total(self):
        # Independent baseline: geometry/colour in the other project's
        # suggestions, never supplied as inputs to the reader.
        with ZipFile(REPLAY) as z:
            replay = json.loads(z.read('record.json'))['payload']['replay']
            frame = next(f for f in replay['frames'] if f['phase']=='settlement')
            raw = z.read('images/'+frame['image']['$jpeg']+'.jpg')
        source = cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
        self.assertEqual(source.shape[:2],(900,1600))
        image = cv2.resize(source,(1280,720),interpolation=cv2.INTER_AREA)
        del source
        left,top,right,bottom = BOARD_BOX
        crop = image[top-40:bottom-40,left:right]
        # Load a single group, keeping the test independent of the OCR session.
        with np.load(REF/'auction-price-solver/gold-icons.npz') as refs:
            sprites = {item['id']:refs[str(item['id'])] for item in CATALOG[2,3,'B']}
        result = read_settlement_board(crop,replay['settlement']['value'],sprites)
        self.assertEqual(result['status'],'complete')
        self.assertEqual(result['occupied_cells'],102)
        self.assertEqual(len(result['items']),36)
        self.assertEqual(
            {(a['x'],a['y'],a['w'],a['h'],a['q']) for a in result['items']},
            {(a['col'],a['row'],a['width'],a['height'],a['rarity'])
             for a in frame['boardSuggestions']})
        self.assertTrue(any(a.get('id')==4300401 for a in result['items']))
        rejected = read_settlement_board(crop,50,sprites)
        self.assertEqual(rejected['status'],'complete')
        self.assertEqual(rejected['grid'],result['grid'])
        self.assertIn('identity_issue',rejected)
        self.assertFalse(any('id' in a or 'price' in a for a in rejected['items']))
