# import time
# import asyncio
# import azure.cognitiveservices.speech as speechsdk
# import asyncio
# from tts import tts_voice
# from tts.tts_voice import EnumVoice
# from myutils import util, config_util
# from myutils import config_util as cfg
# import pygame
# import edge_tts
# from pydub import AudioSegment
# from scheduler.thread_manager import MyThread

# class Speech:
#     def __init__(self):
#         self.ms_tts = False
#         voice_type = tts_voice.get_voice_of(config_util.config["attribute"]["voice"])
#         voice_name = EnumVoice.XIAO_XIAO.value["voiceName"]
#         if voice_type is not None:
#             voice_name = voice_type.value["voiceName"]
#         if config_util.key_ms_tts_key and config_util.key_ms_tts_key is not None and config_util.key_ms_tts_key.strip() != "":
#             self.__speech_config = speechsdk.SpeechConfig(subscription=cfg.key_ms_tts_key, region=cfg.key_ms_tts_region)
#             self.__speech_config.speech_recognition_language = "zh-CN"
#             self.__speech_config.speech_synthesis_voice_name = voice_name
#             self.__speech_config.set_speech_synthesis_output_format(speechsdk.SpeechSynthesisOutputFormat.Riff16Khz16BitMonoPcm)
#             self.__synthesizer = speechsdk.SpeechSynthesizer(speech_config=self.__speech_config, audio_config=None)
#             self.ms_tts = True
#         self.__connection = None
#         self.__history_data = []


#     def __get_history(self, voice_name, style, text):
#         for data in self.__history_data:
#             if data[0] == voice_name and data[1] == style and data[2] == text:
#                 return data[3]
#         return None

#     def connect(self):
#         if self.ms_tts:
#             self.__connection = speechsdk.Connection.from_speech_synthesizer(self.__synthesizer)
#             self.__connection.open(True)
#         util.log(1, "TTS 服务已经连接！")

#     def close(self):
#         if self.__connection is not None:
#             self.__connection.close()

#     #生成mp3音频
#     async def get_edge_tts(self,text,voice,file_url) -> None:
#         communicate = edge_tts.Communicate(text, voice)
#         await communicate.save(file_url)

#     def convert_mp3_to_wav(self, mp3_filepath):
#         audio = AudioSegment.from_mp3(mp3_filepath)
#         # 使用 set_frame_rate 方法设置采样率
#         audio = audio.set_frame_rate(44100)
#         wav_filepath = mp3_filepath.rsplit(".", 1)[0] + ".wav"
#         audio.export(wav_filepath, format="wav")
#         return wav_filepath


#     """
#     文字转语音
#     :param text: 文本信息
#     :param style: 说话风格、语气
#     :returns: 音频文件路径
#     """

#     def to_sample(self, text, style):
#         if self.ms_tts:
#             voice_type = tts_voice.get_voice_of(config_util.config["attribute"]["voice"])
#             voice_name = EnumVoice.XIAO_XIAO.value["voiceName"]
#             if voice_type is not None:
#                 voice_name = voice_type.value["voiceName"]
#             history = self.__get_history(voice_name, style, text)
#             if history is not None:
#                 return history
#             ssml = '<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" xmlns:mstts="https://www.w3.org/2001/mstts" xml:lang="zh-CN">' \
#                    '<voice name="{}">' \
#                    '<mstts:express-as style="{}" styledegree="{}">' \
#                    '{}' \
#                    '</mstts:express-as>' \
#                    '</voice>' \
#                    '</speak>'.format(voice_name, style, 1.8, "<break time='0.2s'/>" + text)
#             result = self.__synthesizer.speak_text_async(text).get()
#             # result = self.__synthesizer.speak_ssml(ssml)#感觉使用sepak_text_async要快很多
#             audio_data_stream = speechsdk.AudioDataStream(result)
#             file_url = './samples/sample-' + str(int(time.time() * 1000)) + '.wav'
#             audio_data_stream.save_to_wav_file(file_url)
#             if result.reason == speechsdk.ResultReason.SynthesizingAudioCompleted:
#                 wav_url = file_url
#                 self.__history_data.append((voice_name, style, text, wav_url))
#                 return wav_url
#             else:
#                 util.log(1, "[x] 语音转换失败！")
#                 util.log(1, "[x] 原因: " + str(result.reason))
#                 return None
#         else:
#             voice_type = tts_voice.get_voice_of(config_util.config["attribute"]["voice"])
#             voice_name = EnumVoice.XIAO_XIAO.value["voiceName"]
#             if voice_type is not None:
#                 voice_name = voice_type.value["voiceName"]
#             history = self.__get_history(voice_name, style, text)
#             if history is not None:
#                 return history
#             ssml = '<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" xmlns:mstts="https://www.w3.org/2001/mstts" xml:lang="zh-CN">' \
#                    '<voice name="{}">' \
#                    '<mstts:express-as style="{}" styledegree="{}">' \
#                    '{}' \
#                    '</mstts:express-as>' \
#                    '</voice>' \
#                    '</speak>'.format(voice_name, style, 1.8, text)
#             try:
#                 file_url = './samples/sample-' + str(int(time.time() * 1000)) + '.mp3'
#                 asyncio.new_event_loop().run_until_complete(self.get_edge_tts(text,voice_name,file_url))
#                 wav_url = self.convert_mp3_to_wav(file_url)
#                 self.__history_data.append((voice_name, style, text, wav_url))
#             except Exception as e :
#                 util.log(1, "[x] 语音转换失败！")
#                 util.log(1, "[x] 原因: " + str(str(e)))
#                 wav_url = None
#             return wav_url


# if __name__ == '__main__':
#     cfg.load_config()
#     sp = Speech()
#     sp.connect()
#     text = "我叫Fay,我今年18岁，很年青。"
#     s = sp.to_sample(text, "cheerful")

#     print(s)
#     sp.close()


import os
import time
import asyncio
import ctypes
from ctypes import c_char_p, c_int, c_uint, POINTER, byref, string_at
from myutils import util, config_util
from myutils import config_util as cfg

class Speech:
    def __init__(self):
        self.ms_tts = False
        self.iflytek_tts = False
        self.__history_data = []

        voice_type = None
        try:
            from tts import tts_voice
            from tts.tts_voice import EnumVoice
            voice_type = tts_voice.get_voice_of(config_util.config["attribute"]["voice"])
            self.voice_name = EnumVoice.XIAO_XIAO.value["voiceName"]
            if voice_type is not None:
                self.voice_name = voice_type.value["voiceName"]
        except Exception:
            self.voice_name = "xiaoyan"

        if config_util.key_ms_tts_key and config_util.key_ms_tts_key.strip() != "":
            import azure.cognitiveservices.speech as speechsdk
            self.__speech_config = speechsdk.SpeechConfig(subscription=cfg.key_ms_tts_key, region=cfg.key_ms_tts_region)
            self.__speech_config.speech_recognition_language = "zh-CN"
            self.__speech_config.speech_synthesis_voice_name = self.voice_name
            self.__speech_config.set_speech_synthesis_output_format(speechsdk.SpeechSynthesisOutputFormat.Riff16Khz16BitMonoPcm)
            self.__synthesizer = speechsdk.SpeechSynthesizer(speech_config=self.__speech_config, audio_config=None)
            self.ms_tts = True
        else:
            try:
                self.msc = ctypes.WinDLL('./msc_x64.dll')
                self.__init_iflytek_funcs()

                # 添加 MSPLogin 初始化
                login_params = b"appid = f6760c2e, work_dir = ./msc"  # 替换为你的 appid 和资源目录
                ret = self.msc.MSPLogin(None, None, login_params)
                if ret != 0:
                    util.log(1, f"[x] MSPLogin失败，code={ret}")
                    return

                self.iflytek_tts = True
                base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../"))
                xiaoyan_jet = os.path.join(base_dir, "msc/res/tts/xiaoyan.jet")
                common_jet = os.path.join(base_dir, "msc/res/tts/common.jet")
                print("xiaoyan.jet exists:", os.path.exists(xiaoyan_jet))
                print("common.jet exists:", os.path.exists(common_jet))
                tts_res_path = f"fo|{xiaoyan_jet};fo|{common_jet}"
                self.iflytek_params = f"engine_type = local, voice_name = xiaoyan, text_encoding = UTF8, " \
                                    f"tts_res_path = {tts_res_path}, sample_rate = 16000, speed = 60, " \
                                    f"volume = 50, pitch = 50, rdn = 2".encode("utf-8")
            except Exception as e:
                util.log(1, f"[x] 科大讯飞离线TTS初始化失败: {e}")
                self.iflytek_tts = False


    def __init_iflytek_funcs(self):
        self.msc.MSPLogin.argtypes = [c_char_p, c_char_p, c_char_p]
        self.msc.MSPLogin.restype = c_int

        self.msc.MSPLogout.argtypes = []
        self.msc.MSPLogout.restype = c_int

        self.msc.QTTSSessionBegin.argtypes = [c_char_p, POINTER(c_int)]
        self.msc.QTTSSessionBegin.restype = c_char_p

        self.msc.QTTSTextPut.argtypes = [c_char_p, c_char_p, c_uint, c_char_p]
        self.msc.QTTSTextPut.restype = c_int

        self.msc.QTTSAudioGet.argtypes = [c_char_p, POINTER(c_uint), POINTER(c_int), POINTER(c_int)]
        self.msc.QTTSAudioGet.restype = ctypes.c_void_p

        self.msc.QTTSSessionEnd.argtypes = [c_char_p, c_char_p]
        self.msc.QTTSSessionEnd.restype = c_int


    def __get_history(self, voice_name, style, text):
        for data in self.__history_data:
            if data[0] == voice_name and data[1] == style and data[2] == text:
                return data[3]
        return None

    def connect(self):
        # ms_tts需要打开连接，科大讯飞离线不需要
        if self.ms_tts:
            import azure.cognitiveservices.speech as speechsdk
            self.__connection = speechsdk.Connection.from_speech_synthesizer(self.__synthesizer)
            self.__connection.open(True)
            util.log(1, "微软云TTS服务已经连接！")
        elif self.iflytek_tts:
            util.log(1, "科大讯飞离线TTS服务已初始化！")

    def close(self):
        if self.ms_tts and hasattr(self, "__connection") and self.__connection is not None:
            self.__connection.close()

        if self.iflytek_tts and hasattr(self, "msc"):
            self.msc.MSPLogout()
            util.log(1, "科大讯飞TTS资源已释放。")


    def __iflytek_text_to_speech(self, text, filename):
        # 参考C++逻辑，Python调用DLL完成TTS写文件
        if not self.iflytek_tts:
            util.log(1, "[x] 科大讯飞离线TTS未初始化")
            return None

        ret = c_int(0)
        sessionID = self.msc.QTTSSessionBegin(self.iflytek_params, byref(ret))
        if ret.value != 0 or not sessionID:
            util.log(1, f"[x] QTTSSessionBegin失败, code={ret.value}")
            return None

        text_bytes = text.encode("utf-8")
        ret_code = self.msc.QTTSTextPut(sessionID, text_bytes, len(text_bytes), None)
        if ret_code != 0:
            self.msc.QTTSSessionEnd(sessionID, b"TextPutError")
            util.log(1, f"[x] QTTSTextPut失败, code={ret_code}")
            return None

        try:
            with open(filename, "wb") as f:
                # 写wav头部占位符44字节
                f.write(b'\x00' * 44)

                audio_len = c_uint(0)
                synth_status = c_int(1)  # MSP_TTS_FLAG_STILL_HAVE_DATA
                err_code = c_int(0)
                total_audio = b''

                while synth_status.value != 2:  # MSP_TTS_FLAG_DATA_END
                    data_ptr = self.msc.QTTSAudioGet(sessionID, byref(audio_len), byref(synth_status), byref(err_code))
                    if err_code.value != 0:
                        util.log(1, f"[x] QTTSAudioGet失败, code={err_code.value}")
                        self.msc.QTTSSessionEnd(sessionID, b"AudioGetError")
                        return None
                    if data_ptr:
                        data = string_at(data_ptr, audio_len.value)
                        f.write(data)
                        total_audio += data
                    # time.sleep(0.01)
                
                # 更新wav头
                data_size = len(total_audio)
                file_size = data_size + 44 - 8
                f.seek(0)
                # RIFF
                f.write(b"RIFF")
                f.write(file_size.to_bytes(4, 'little'))
                f.write(b"WAVEfmt ")
                f.write((16).to_bytes(4, 'little'))  # fmt chunk size
                f.write((1).to_bytes(2, 'little'))   # PCM format
                f.write((1).to_bytes(2, 'little'))   # mono
                f.write((16000).to_bytes(4, 'little'))  # sample rate
                f.write((16000 * 2).to_bytes(4, 'little'))  # byte rate
                f.write((2).to_bytes(2, 'little'))   # block align
                f.write((16).to_bytes(2, 'little'))  # bits per sample
                f.write(b"data")
                f.write(data_size.to_bytes(4, 'little'))
        finally:
            self.msc.QTTSSessionEnd(sessionID, b"Normal")

        return filename

    def to_sample(self, text, style):
        # 优先微软在线TTS
        if self.ms_tts:
            history = self.__get_history(self.voice_name, style, text)
            if history is not None:
                return history
            import azure.cognitiveservices.speech as speechsdk
            ssml = '<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" ' \
                   'xmlns:mstts="https://www.w3.org/2001/mstts" xml:lang="zh-CN">' \
                   '<voice name="{}">' \
                   '<mstts:express-as style="{}" styledegree="{}">' \
                   '{}<break time="0.2s"/>' \
                   '</mstts:express-as>' \
                   '</voice>' \
                   '</speak>'.format(self.voice_name, style, 1.8, text)
            result = self.__synthesizer.speak_text_async(text).get()
            audio_data_stream = speechsdk.AudioDataStream(result)
            file_url = './samples/sample-' + str(int(time.time() * 1000)) + '.wav'
            audio_data_stream.save_to_wav_file(file_url)
            if result.reason == speechsdk.ResultReason.SynthesizingAudioCompleted:
                self.__history_data.append((self.voice_name, style, text, file_url))
                return file_url
            else:
                util.log(1, "[x] 微软TTS语音转换失败！原因: " + str(result.reason))
                return None

        # 否则用科大讯飞离线TTS
        elif self.iflytek_tts:
            history = self.__get_history(self.voice_name, style, text)
            if history is not None:
                return history
            file_url = './samples/sample-' + str(int(time.time() * 1000)) + '.wav'
            wav_path = self.__iflytek_text_to_speech(text, file_url)
            if wav_path is not None:
                self.__history_data.append((self.voice_name, style, text, wav_path))
            else:
                util.log(1, "[x] 科大讯飞离线TTS语音转换失败！")
            return wav_path

        # 都没有，返回None
        else:
            util.log(1, "[x] 没有可用的TTS服务")
            return None


if __name__ == '__main__':
    cfg.load_config()
    sp = Speech()
    sp.connect()
    text = "我叫Fay，我今年18岁，很年轻。"
    wav = sp.to_sample(text, "cheerful")
    print("合成音频路径:", wav)
    sp.close()
