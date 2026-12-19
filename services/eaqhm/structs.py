# -*- coding: utf-8 -*-
"""
Created on Wed Jan 27 21:00:39 2021

@author: Panagiotis Antivasis
"""
from numpy import asarray


def _toFloatList(values):
    '''
    Converts per-harmonic values to a list of floats. The values built by
    misc.arrayByIndex are object arrays whose elements are either 0 (an unused
    harmonic) or one-element arrays, so each element is flattened.
    '''
    return [float(asarray(v).reshape(-1)[0]) for v in values]


class Deterministic:
    def __init__(self, ti = [], isSpeech = False, isVoiced = False, a0 = [], amplitudes = [], frange = [], \
                 pk = []):
        self.ti = ti
        self.isSpeech = isSpeech
        self.isVoiced = isVoiced
        self.a0 = a0
        self.ak = amplitudes
        self.frange = frange
        self.pk = pk

    def to_dict(self):
        '''
        Returns the frame as a dict of plain Python values, for JSON.
        ak, frange and pk hold one value per harmonic (0 when unused),
        and are empty for unvoiced frames, where a0 is None.
        '''
        a0 = asarray(self.a0).reshape(-1)
        return {
            "ti": int(self.ti),
            "isSpeech": bool(self.isSpeech),
            "isVoiced": bool(self.isVoiced),
            "a0": float(a0[0]) if a0.size else None,
            "ak": _toFloatList(self.ak),
            "frange": _toFloatList(self.frange),
            "pk": _toFloatList(self.pk),
        }

    def __str__(self):
        return str(self.__dict__)
    
    def __repr__(self):
        return self.__str__()

class Frame:
    def __init__(self, ti, isSpeech, isVoiced):
        self.ti = ti
        self.isSpeech = isSpeech
        self.isVoiced = isVoiced
    
    def __str__(self):
        return str(self.__dict__)
    
    def __repr__(self):
        return self.__str__()