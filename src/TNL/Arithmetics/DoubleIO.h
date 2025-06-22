// SPDX-FileComment: This file is part of TNL - Template Numerical Library (https://tnl-project.org/)
// SPDX-License-Identifier: MIT

/***
 * Authors:
 * Oberhuber Tomas, tomas.oberhuber@fjfi.cvut.cz
 * Stloukal Frantisek, fstlouka@cern.ch
 */

#ifndef DOUBLEIO_H
#define DOUBLEIO_H
// I/O functions
#pragma once

#include "Double.h"
namespace TNL::Arithmetics {

template< typename T >
std::ostream&
operator<<( std::ostream& os, const Double< T >& DD )
{
   bool showpos = ( os.flags() & std::ios_base::showpos ) != 0;
   bool uppercase = ( os.flags() & std::ios_base::uppercase ) != 0;
   return os << DD.to_string( os.precision(), os.width(), os.flags(), showpos, uppercase, os.fill() );
}

template< typename T >
__host__
std::string
Double< T >::to_string( int precision, int width, std::ios_base::fmtflags fmt, bool showpos, bool uppercase, char fill ) const
{
   std::string s;
   bool fixed = ( fmt & std::ios_base::fixed ) != 0;
   bool sgn = true;
   int i, e = 0;

   if( this->is_nan() ) {
      s = uppercase ? "NAN" : "nan";
      sgn = false;
   }
   else {
      if( *this < 0.0F )
         s += '-';
      else if( showpos )
         s += '+';
      else
         sgn = false;

      if( this->is_inf() ) {
         s += uppercase ? "INF" : "inf";
      }
      else if( this->is_zero() ) {
         /* Zero case */
         s += '0';
         if( precision > 0 ) {
            s += '.';
            s.append( precision, '0' );
         }
      }
      else {
         /* Non-zero case */
         int off = ( fixed ? ( 1 + to_int( floorD( log10( abs( *this ) ) ) ) ) : 1 );
         int d = precision + off;

         int d_with_extra = d;
         if( fixed )
            d_with_extra = std::max( 60, d );  // longer than the max accuracy for DD

         // highly special case - fixed mode, precision is zero, abs(*this) < 1.0
         // without this trap a number like 0.9 printed fixed with 0 precision prints as 0
         // should be rounded to 1.
         if( fixed && ( precision == 0 ) && ( abs( *this ) < 1.0F ) ) {
            if( abs( *this ) >= 0.5F )
               s += '1';
            else
               s += '0';

            return s;
         }

         // handle near zero to working precision (but not exactly zero)
         if( fixed && d <= 0 ) {
            s += '0';
            if( precision > 0 ) {
               s += '.';
               s.append( precision, '0' );
            }
         }
         else {  // default

            char* t;  //  = new char[d+1];
            int j;

            if( fixed ) {
               t = new char[ d_with_extra + 1 ];
               to_digits( t, e, d_with_extra );
            }
            else {
               t = new char[ d + 1 ];
               to_digits( t, e, d );
            }

            if( fixed ) {
               // fix the string if it's been computed incorrectly
               // round here in the decimal string if required
               round_string( t, d + 1, &off );

               if( off > 0 ) {
                  for( i = 0; i < off; i++ )
                     s += t[ i ];
                  if( precision > 0 ) {
                     s += '.';
                     for( j = 0; j < precision; j++, i++ )
                        s += t[ i ];
                  }
               }
               else {
                  s += "0.";
                  if( off < 0 )
                     s.append( -off, '0' );
                  for( i = 0; i < d; i++ )
                     s += t[ i ];
               }
            }
            else {
               s += t[ 0 ];
               if( precision > 0 )
                  s += '.';

               for( i = 1; i <= precision; i++ )
                  s += t[ i ];
            }
            delete[] t;
         }
      }

      // trap for improper offset with large values
      // without this trap, output of values of the for 10^j - 1 fail for j > 28
      // and are output with the point in the wrong place, leading to a dramatically off value
      if( fixed && ( precision > 0 ) ) {
         // make sure that the value isn't dramatically larger
         T from_string = atof( s.c_str() );

         // if this ratio is large, then we've got problems
         if( fabs( from_string / this->data[ 0 ] ) > 3.0F ) {
            // loop on the string, find the point, move it up one
            // don't act on the first character
            for( i = 1; i < static_cast< int >( s.length() ); i++ ) {
               if( s[ i ] == '.' ) {
                  s[ i ] = s[ i - 1 ];
                  s[ i - 1 ] = '.';
                  break;
               }
            }

            from_string = atof( s.c_str() );
            // if this ratio is large, then the string has not been fixed
            if( fabs( from_string / this->data[ 0 ] ) > 3.0F ) {
               Double< T >::error( "Re-rounding unsuccessful in large number fixed point trap." );
            }
         }
      }

      if( ! fixed && ! this->is_inf() ) {
         /* Fill in exponent part */
         s += uppercase ? 'E' : 'e';
         append_expn( s, e );
      }
   }

   /* Fill in the blanks */
   int len = s.length();
   if( len < width ) {
      int delta = width - len;
      if( ( fmt & std::ios_base::internal ) != 0 ) {
         if( sgn )
            s.insert( static_cast< std::string::size_type >( 1 ), delta, fill );
         else
            s.insert( static_cast< std::string::size_type >( 0 ), delta, fill );
      }
      else if( ( fmt & std::ios_base::left ) != 0 ) {
         s.append( delta, fill );
      }
      else {
         s.insert( static_cast< std::string::size_type >( 0 ), delta, fill );
      }
   }

   return s;
}

__cuda_callable__
inline void
round_string( char* s, int precision, int* offset )
{
   /*
    Input string must be all digits or errors will occur.
    */

   int i;
   int D = precision;

   /* Round, handle carry */
   if( s[ D - 1 ] >= '5' ) {
      s[ D - 2 ]++;

      i = D - 2;
      while( i > 0 && s[ i ] > '9' ) {
         s[ i ] -= 10;
         s[ --i ]++;
      }
   }

   /* If first digit is 10, shift everything. */
   if( s[ 0 ] > '9' ) {
      // e++; // don't modify exponent here
      for( i = precision; i >= 2; i-- )
         s[ i ] = s[ i - 1 ];
      s[ 0 ] = '1';
      s[ 1 ] = '0';

      ( *offset )++;  // now offset needs to be increased by one
      precision++;
   }

   s[ precision ] = 0;  // add terminator for array
}

template< typename T >
void
Double< T >::to_digits( char* s, int& expn, const int precision ) const
{
   const int D = precision + 1; /* number of digits to compute */

   Double< T > r = abs( *this );
   /* exponent */
   int i;
   int d;

   if( data[ 0 ] == 0.0F ) {
      /* this == 0.0 */
      expn = 0;
      for( i = 0; i < precision; i++ )
         s[ i ] = '0';
      return;
   }

   /* First determine the (approximate) exponent. */
   int e = static_cast< int >( std::floor( std::log10( std::abs( data[ 0 ] ) ) ) );

   if constexpr( std::is_same_v< T, double > ) {
      if( e < -300 ) {
         r *= pow(Double<T>(10.0F), 300); // *10^300
         r /= pow(Double<T>(10.0F), (e + 300));
         /*r = ldexp( r, 53 );
         r *= pow(Double< T >( 10.0F ) , e);
         r = ldexp( r, -53 );*/
      }
      else if( e > 300 ) {
         r = ldexp( r, -53 );
         r /= pow(Double< T >( 10.0F ) , e);
         r = ldexp( r, 53 );
      }
      else {
         r /= pow(Double< T >( 10.0F ) , e);
      }
   }
   else if constexpr( std::is_same_v< T, float > ) {
      if( e < -30 ) {
         r *= pow(Double<T>(10.0F) , 15);      // *10^30
         r /= pow(Double<T>(10.0F) , (e + 15));
         /*r = ldexp( r, 24 );
         r *= pow(Double< T >( 10.0F ) , e);
         r = ldexp( r, -24 );*/
      }
      else if( e > 30 ) {
         r = ldexp( r, -26 );  // Scale by 2^-24 (float precision)
         r /= pow(Double< T >( 10.0F ) , e);
         r = ldexp( r, 26 );  // Scale back by 2^24
      }
      else {
         r /= pow(Double< T >( 10.0F ) , e);
      }
   }

   /* Fix exponent if we are off by one */
   if( r >= 10.0F ) {
      r /= 10.0F;
      ++e;
   }
   else if( r < 1.0F ) {
      r *= 10.0F;
      --e;
   }

   if( r >= 10.0F || r < 1.0F ) {
      printf( "My residual: %e, %e my exponent %d\n", r[ 0 ], r[ 1 ], e );
      Double< T >::error( "(Double<T>::to_digits): can't compute exponent. exp " );
      return;
   }

   /* Extract the digits */
   for( i = 0; i < D; i++ ) {
      d = static_cast< int >( r[ 0 ] );
      r -= static_cast< T >( d );
      r *= 10.0F;

      s[ i ] = static_cast< char >( d + '0' );
   }

   /* Fix out of range digits. */
   for( i = D - 1; i > 0; i-- ) {
      if( s[ i ] < '0' ) {
         s[ i - 1 ]--;
         s[ i ] += 10;
      }
      else if( s[ i ] > '9' ) {
         s[ i - 1 ]++;
         s[ i ] -= 10;
      }
   }

   if( s[ 0 ] <= '0' ) {
      Double< T >::error( "(Double<T>::to_digits): non-positive leading digit." );
      return;
   }

   /* Round, handle carry */
   if( s[ D - 1 ] >= '5' ) {
      s[ D - 2 ]++;

      i = D - 2;
      while( i > 0 && s[ i ] > '9' ) {
         s[ i ] -= 10;
         s[ --i ]++;
      }
   }

   /* If first digit is 10, shift everything. */
   if( s[ 0 ] > '9' ) {
      ++e;
      for( i = precision; i >= 2; i-- )
         s[ i ] = s[ i - 1 ];
      s[ 0 ] = '1';
      s[ 1 ] = '0';
   }

   s[ precision ] = 0;
   expn = e;
}

__cuda_callable__
inline void
append_expn( std::string& str, int expn )
{
   int k;

   str += ( expn < 0 ? '-' : '+' );
   expn = std::abs( expn );

   if( expn >= 100 ) {
      k = ( expn / 100 );
      str += '0' + k;
      expn -= 100 * k;
   }

   k = ( expn / 10 );
   str += '0' + k;
   expn -= 10 * k;

   str += '0' + expn;
}

template< typename T >
__cuda_callable__
constexpr int
Double< T >::get_default_precision()
{
   if constexpr( std::is_same_v< T, float > )
      return 14;
   else if constexpr( std::is_same_v< T, double > )
      return 32;
   else
      return 6;
}

template< typename T >
__device__
__host__
char*
Double< T >::to_cstr( int precision, bool uppercase, bool showpos ) const
{
   // sign-float-float-dot-exponent-\0
   //    1+    7+    7+  1+       2+ 1     = 19

   // sign-double-double-dot-exponent-\0
   //    1+   17+    17+  1+       2+  1   = 40

   constexpr int buf_size = std::is_same_v< T, float > ? 20 :

                          std::is_same_v< T, double > ? 41
                                                      : 2;

   static __thread char cstr[ buf_size ];

   int realPrecision = precision;
   int maxPrecision = precision;

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wstringop-overflow"

   if constexpr( std::is_same_v< T, float > ) {
      if( this->data[ 1 ] != 0.0F )
         realPrecision = precision <= 15 ? precision : 15;
      else
         realPrecision = precision <= 8 ? precision : 8;

      maxPrecision = precision <= 15 ? precision : 15;
   }
   else if constexpr( std::is_same_v< T, double > ) {
      if( this->data[ 1 ] != 0.0F )
         realPrecision = precision <= 34 ? precision : 34;
      else
         realPrecision = precision <= 17 ? precision : 17;

      maxPrecision = precision <= 34 ? precision : 34;
   }

   int i = 0;
   int e = 0;

   if( this->is_nan() ) {
      cstr[ 0 ] = uppercase ? 'N' : 'n';
      cstr[ 1 ] = uppercase ? 'A' : 'a';
      cstr[ 2 ] = uppercase ? 'N' : 'n';
      cstr[ 3 ] = '\0';
      return cstr;
   }

   // Sign
   if( *this < 0.0F ) {
      cstr[ i++ ] = '-';
   }
   else if( showpos ) {
      cstr[ i++ ] = '+';
   }

   if( this->is_inf() ) {
      cstr[ i++ ] = uppercase ? 'I' : 'i';
      cstr[ i++ ] = uppercase ? 'N' : 'n';
      cstr[ i++ ] = uppercase ? 'F' : 'f';
      cstr[ i ] = '\0';
      return cstr;
   }

   if( this->is_zero() ) {
      cstr[ i++ ] = '0';
      if( precision > 0 ) {
         cstr[ i++ ] = '.';
         for( int j = 0; j < maxPrecision; j++ )
            cstr[ i++ ] = '0';
      }
      cstr[ i ] = '\0';
      return cstr;
   }

   int d = precision + 1;

   static __thread char t[ buf_size ];
   this->to_digits( t, e, d );

   cstr[ i++ ] = t[ 0 ];
   if( precision > 0 )
      cstr[ i++ ] = '.';

   for( int j = 1; j <= realPrecision; j++ )
      cstr[ i++ ] = t[ j ];
   for( int j = realPrecision; j <= maxPrecision; j++ )
      cstr[ i++ ] = '0';

   cstr[ i++ ] = uppercase ? 'E' : 'e';

   int expn = e;
   int k;

   cstr[ i++ ] = ( expn < 0 ? '-' : '+' );
   expn = std::abs( expn );

   if( expn >= 100 ) {
      k = ( expn / 100 );
      cstr[ i++ ] = '0' + k;
      expn -= 100 * k;
   }

   k = ( expn / 10 );
   cstr[ i++ ] = '0' + k;
   expn -= 10 * k;

   cstr[ i++ ] = '0' + expn;

   return cstr;

#pragma GCC diagnostic pop
}
}  //namespace TNL::Arithmetics
#endif  //DOUBLEIO_H
